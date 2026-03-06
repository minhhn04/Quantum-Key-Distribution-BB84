#!/usr/bin/env python3
"""
bb84_fpga_demo.py — Interactive BB84 QKD Demo: PC ↔ FPGA
==========================================================

This script demonstrates the full BB84 pipeline:
  PC (Alice) → UART → FPGA processes → UART → PC (Bob receives)

The FPGA must be configured with top_module_v9.v and SW[9]=1 (PC input mode).

USAGE:
  python bb84_fpga_demo.py --port COM29                  # Interactive demo
  python bb84_fpga_demo.py --port COM29 --batch 200      # Batch 200 qubits
  python bb84_fpga_demo.py --port COM29 --batch 500 --turb-sweep  # All 5 levels
  python bb84_fpga_demo.py --simulate                    # Offline simulation (no FPGA)

PROTOCOL:
  PC → FPGA: 1 byte per qubit
    Bit[7]=1 (qubit command), Bit[2]=alice_data, Bit[1]=alice_basis, Bit[0]=bob_basis
  FPGA → PC: ASCII response per qubit
    @a_data,a_basis,b_basis,bob_bit,bmatch,error,irrad,total_hex,sifted_hex,errors_hex*\r\n

REQUIREMENTS:
  pip install pyserial numpy matplotlib
"""

import sys
import os
import time
import random
import argparse
import struct
from collections import defaultdict
from datetime import datetime

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


# ════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════
LEVEL_PARAMS = {
    1: {'alpha': 11.651, 'beta': 10.122, 'sigma2': 0.1931, 'name': 'WEAK'},
    2: {'alpha':  5.978, 'beta':  4.398, 'sigma2': 0.4327, 'name': 'MILD'},
    3: {'alpha':  4.198, 'beta':  2.269, 'sigma2': 0.7838, 'name': 'MODERATE'},
    4: {'alpha':  4.120, 'beta':  1.435, 'sigma2': 1.1087, 'name': 'STRONG'},
    5: {'alpha':  5.272, 'beta':  1.134, 'sigma2': 1.2392, 'name': 'SEVERE'},
}


# ════════════════════════════════════════════════════════════════
# UART COMMUNICATION
# ════════════════════════════════════════════════════════════════
def encode_qubit_cmd(alice_data, alice_basis, bob_basis):
    """Encode a qubit command as a single byte for FPGA."""
    # Bit[7]=1 (qubit cmd), Bit[2]=data, Bit[1]=alice_basis, Bit[0]=bob_basis
    return 0x80 | ((alice_data & 1) << 2) | ((alice_basis & 1) << 1) | (bob_basis & 1)


def encode_reset_cmd():
    """Encode a reset statistics command."""
    return 0x01


def encode_status_cmd():
    """Encode a status request command."""
    return 0x02


def parse_qubit_response(line):
    """Parse per-qubit response from FPGA.
    Format: @a_data,a_basis,b_basis,bob_bit,bmatch,error,irrad,total,sifted,errors*\r\n
    """
    line = line.strip()
    if not line.startswith('@') or '*' not in line:
        return None
    try:
        body = line[1:line.index('*')]
        parts = body.split(',')
        if len(parts) < 10:
            return None
        return {
            'a_data':     int(parts[0]),
            'a_basis':    int(parts[1]),
            'b_basis':    int(parts[2]),
            'bob_bit':    int(parts[3]),
            'basis_match': int(parts[4]),
            'data_error': int(parts[5]),
            'irradiance': int(parts[6]),
            'total':      int(parts[7], 16),
            'sifted':     int(parts[8], 16),
            'errors':     int(parts[9], 16),
        }
    except (ValueError, IndexError):
        return None


class FPGAConnection:
    """Manages UART communication with FPGA."""

    def __init__(self, port, baud=115200, timeout=2.0):
        if not HAS_SERIAL:
            raise ImportError("pyserial is required: pip install pyserial")
        self.ser = serial.Serial(port, baud, timeout=timeout)
        time.sleep(0.5)  # Wait for FPGA to be ready
        self.ser.reset_input_buffer()

    def send_qubit(self, alice_data, alice_basis, bob_basis):
        """Send one qubit command and receive result."""
        cmd = encode_qubit_cmd(alice_data, alice_basis, bob_basis)
        self.ser.write(bytes([cmd]))
        # Wait for response
        start = time.time()
        while time.time() - start < 2.0:
            line = self.ser.readline().decode('ascii', errors='ignore')
            if line.startswith('@'):
                return parse_qubit_response(line)
        return None

    def send_reset(self):
        """Reset FPGA statistics."""
        self.ser.write(bytes([encode_reset_cmd()]))
        time.sleep(0.1)

    def send_status(self):
        """Request status report."""
        self.ser.write(bytes([encode_status_cmd()]))
        time.sleep(0.2)
        lines = []
        while self.ser.in_waiting:
            lines.append(self.ser.readline().decode('ascii', errors='ignore'))
        return lines

    def close(self):
        self.ser.close()


# ════════════════════════════════════════════════════════════════
# OFFLINE SIMULATION (No FPGA required)
# ════════════════════════════════════════════════════════════════
class SimulatedFPGA:
    """Simulates FPGA behavior for offline testing."""

    def __init__(self, turb_level=3, fade_thresh=0.3):
        self.turb_level = turb_level
        self.fade_thresh = fade_thresh
        p = LEVEL_PARAMS.get(turb_level, LEVEL_PARAMS[3])
        self.alpha = p['alpha']
        self.beta = p['beta']
        self.total = 0
        self.sifted = 0
        self.errors = 0

    def send_qubit(self, alice_data, alice_basis, bob_basis):
        """Simulate BB84 qubit processing with Gamma-Gamma fading."""
        if HAS_NUMPY:
            x1 = np.random.gamma(self.alpha, 1.0 / self.alpha)
            x2 = np.random.gamma(self.beta,  1.0 / self.beta)
        else:
            x1 = random.gammavariate(self.alpha, 1.0 / self.alpha)
            x2 = random.gammavariate(self.beta,  1.0 / self.beta)
        fading = x1 * x2
        irradiance = min(int(fading * 128), 255)

        # Bob's measurement
        if fading < self.fade_thresh:
            bob_bit = random.randint(0, 1)  # Random due to deep fade
        else:
            if alice_basis == bob_basis:
                bob_bit = alice_data  # Correct measurement
            else:
                bob_bit = random.randint(0, 1)  # Wrong basis → random

        basis_match = 1 if alice_basis == bob_basis else 0
        data_error = 1 if (basis_match and alice_data != bob_bit) else 0

        self.total += 1
        if basis_match:
            self.sifted += 1
            if data_error:
                self.errors += 1

        return {
            'a_data': alice_data,
            'a_basis': alice_basis,
            'b_basis': bob_basis,
            'bob_bit': bob_bit,
            'basis_match': basis_match,
            'data_error': data_error,
            'irradiance': irradiance,
            'total': self.total,
            'sifted': self.sifted,
            'errors': self.errors,
        }

    def send_reset(self):
        self.total = 0
        self.sifted = 0
        self.errors = 0

    def send_status(self):
        return [f"Simulated: total={self.total} sifted={self.sifted} errors={self.errors}"]

    def close(self):
        pass


# ════════════════════════════════════════════════════════════════
# DEMO FUNCTIONS
# ════════════════════════════════════════════════════════════════
def print_header():
    """Print demo header."""
    print("\n" + "=" * 70)
    print("  BB84 QKD Interactive Demo: PC (Alice) → FPGA → PC (Bob)")
    print("  FPGA-Based Adaptive QKD over Gamma-Gamma FSO Channels")
    print("=" * 70)


def print_qubit_table_header():
    """Print table header for qubit-by-qubit results."""
    print(f"\n{'#':>5} | {'A_bit':>5} {'A_bas':>5} | {'B_bas':>5} {'B_bit':>5} | "
          f"{'Match':>5} {'Error':>5} | {'Irrad':>5} | {'QBER':>7} | {'Sifted':>6} | Key")
    print("-" * 90)


def format_basis(b):
    return "Z(+)" if b == 0 else "X(×)"


def format_qubit_state(data, basis):
    states = {(0, 0): "|0⟩", (1, 0): "|1⟩", (0, 1): "|+⟩", (1, 1): "|-⟩"}
    return states.get((data, basis), "?")


def run_interactive_demo(conn, n_qubits=50, verbose=True):
    """Run interactive demo: Alice sends bits, Bob receives via FPGA."""
    print_header()
    print(f"\n  Sending {n_qubits} qubits through FPGA channel...\n")

    # Reset statistics
    conn.send_reset()
    time.sleep(0.2)

    alice_key = []
    bob_key = []
    results = []
    qber_history = []

    if verbose:
        print_qubit_table_header()

    for i in range(n_qubits):
        # Alice generates random bit and basis
        alice_data = random.randint(0, 1)
        alice_basis = random.randint(0, 1)
        bob_basis = random.randint(0, 1)

        # Send to FPGA
        resp = conn.send_qubit(alice_data, alice_basis, bob_basis)

        if resp is None:
            if verbose:
                print(f"{i+1:>5} | TIMEOUT — no response from FPGA")
            continue

        results.append(resp)

        # Track sifted keys
        if resp['basis_match']:
            alice_key.append(alice_data)
            bob_key.append(resp['bob_bit'])

        # Running QBER
        qber = 0.0
        if resp['sifted'] > 0:
            qber = 100.0 * resp['errors'] / resp['sifted']
        qber_history.append(qber)

        # Print per-qubit result
        if verbose:
            key_char = ""
            if resp['basis_match']:
                if resp['data_error']:
                    key_char = "✗ ERR"
                else:
                    key_char = f"✓ {resp['bob_bit']}"
            else:
                key_char = "—"

            irrad_bar = "█" * max(1, resp['irradiance'] // 32)
            print(f"{i+1:>5} | "
                  f"{alice_data:>5} {format_basis(alice_basis):>5} | "
                  f"{format_basis(bob_basis):>5} {resp['bob_bit']:>5} | "
                  f"{'YES' if resp['basis_match'] else ' no':>5} "
                  f"{'ERR' if resp['data_error'] else '  -':>5} | "
                  f"{resp['irradiance']:>3}{irrad_bar:>2} | "
                  f"{qber:>6.2f}% | "
                  f"{resp['sifted']:>6} | {key_char}")

    # ── Summary ──
    total = len(results)
    sifted = len(alice_key)
    errors = sum(1 for a, b in zip(alice_key, bob_key) if a != b)
    qber_final = 100.0 * errors / sifted if sifted > 0 else 0
    key_eff = 100.0 * sifted / total if total > 0 else 0
    retained = 100.0 * (sifted - errors) / total if total > 0 else 0

    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Total qubits sent:      {total}")
    print(f"  Basis matches (sifted): {sifted} ({key_eff:.1f}%)")
    print(f"  Errors detected:        {errors}")
    print(f"  QBER:                   {qber_final:.2f}%")
    print(f"  Secure key rate:        {retained:.1f}%")
    print(f"  BB84 security:          {'✓ SECURE' if qber_final < 11 else '✗ INSECURE (QBER > 11%)'}")

    # ── Key comparison ──
    print(f"\n  Alice's sifted key (first 40): {''.join(str(b) for b in alice_key[:40])}")
    print(f"  Bob's   sifted key (first 40): {''.join(str(b) for b in bob_key[:40])}")
    mismatches = [i for i, (a, b) in enumerate(zip(alice_key[:40], bob_key[:40])) if a != b]
    if mismatches:
        marker = list(" " * min(40, len(alice_key)))
        for m in mismatches:
            if m < len(marker):
                marker[m] = "^"
        print(f"  Errors:                        {''.join(marker)}")
    print("=" * 70)

    return {
        'results': results,
        'alice_key': alice_key,
        'bob_key': bob_key,
        'qber_history': qber_history,
        'qber_final': qber_final,
        'key_eff': key_eff,
        'retained': retained,
    }


def run_turb_sweep(conn, n_per_level=100, is_sim=False):
    """Sweep all 5 turbulence levels and compare QBER."""
    print_header()
    print("\n  TURBULENCE LEVEL SWEEP")
    print("  " + "-" * 50)

    sweep_results = {}

    for lvl in range(1, 6):
        p = LEVEL_PARAMS[lvl]
        print(f"\n  ── Level {lvl}: {p['name']} (α={p['alpha']:.3f}, β={p['beta']:.3f}) ──")

        if is_sim:
            conn_lvl = SimulatedFPGA(turb_level=lvl)
        else:
            print(f"  Set FPGA switches: SW[7:5]={lvl:03b}, SW[4]=1, SW[9]=1")
            input(f"  Press ENTER when ready...")
            conn_lvl = conn
            conn_lvl.send_reset()
            time.sleep(0.3)

        demo = run_interactive_demo(conn_lvl, n_per_level, verbose=False)
        sweep_results[lvl] = demo

        print(f"  Result: QBER = {demo['qber_final']:.2f}%  |  "
              f"Sifted = {demo['key_eff']:.1f}%  |  "
              f"Secure Key = {demo['retained']:.1f}%")

        if is_sim:
            conn_lvl.close()

    # ── Plot sweep results ──
    if HAS_PLOT and HAS_NUMPY:
        plot_turbulence_sweep(sweep_results)

    return sweep_results


def plot_turbulence_sweep(sweep_results):
    """Plot QBER vs turbulence level."""
    levels = sorted(sweep_results.keys())
    names = [LEVEL_PARAMS[l]['name'] for l in levels]
    qbers = [sweep_results[l]['qber_final'] for l in levels]
    key_effs = [sweep_results[l]['key_eff'] for l in levels]
    retained = [sweep_results[l]['retained'] for l in levels]
    sigma2s = [LEVEL_PARAMS[l]['sigma2'] for l in levels]
    colors = ['#22c55e', '#3b82f6', '#f59e0b', '#ef4444', '#7c3aed']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('BB84 QKD — FPGA Demo: QBER vs Turbulence Level',
                 fontsize=14, fontweight='bold')

    # Panel 1: QBER bar chart
    ax = axes[0]
    bars = ax.bar(range(len(levels)), qbers, color=colors, alpha=0.85, edgecolor='k')
    ax.axhline(y=11, color='red', linestyle='--', alpha=0.7, label='BB84 Limit (11%)')
    for bar, q in zip(bars, qbers):
        ax.text(bar.get_x() + bar.get_width() / 2, q + 0.3,
                f'{q:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"L{l}\n{n}" for l, n in zip(levels, names)], fontsize=9)
    ax.set_ylabel('QBER (%)')
    ax.set_title('QBER by Turbulence Level')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Panel 2: QBER vs scintillation index
    ax2 = axes[1]
    ax2.plot(sigma2s, qbers, 'o-', color='#ef4444', linewidth=2.5, markersize=8, label='FPGA QBER')
    ax2.axhline(y=11, color='gray', linestyle='--', alpha=0.5)
    for l, s, q in zip(levels, sigma2s, qbers):
        ax2.annotate(LEVEL_PARAMS[l]['name'], (s, q), (5, 5),
                     textcoords='offset points', fontsize=8, color='#666')
    ax2.set_xlabel('Scintillation Index σ²_I')
    ax2.set_ylabel('QBER (%)')
    ax2.set_title('QBER vs σ²_I')
    ax2.grid(True, alpha=0.3)

    # Panel 3: Key metrics stacked
    ax3 = axes[2]
    x = np.arange(len(levels))
    w = 0.25
    ax3.bar(x - w, key_effs, w, label='Key Efficiency (%)', color='#3b82f6', alpha=0.8)
    ax3.bar(x, retained, w, label='Secure Key Rate (%)', color='#22c55e', alpha=0.8)
    ax3.bar(x + w, qbers, w, label='QBER (%)', color='#ef4444', alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"L{l}" for l in levels])
    ax3.set_ylabel('Percentage (%)')
    ax3.set_title('All Metrics Comparison')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = f'bb84_demo_sweep_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"\n  ✅ Chart saved: {fname}")
    plt.show()


def plot_realtime_qber(qber_history, title="Real-time QBER"):
    """Plot QBER evolution over time."""
    if not HAS_PLOT:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(qber_history, color='#ef4444', linewidth=1.5, alpha=0.8)
    ax.axhline(y=11, color='gray', linestyle='--', alpha=0.5, label='BB84 Limit (11%)')
    ax.fill_between(range(len(qber_history)), qber_history, alpha=0.15, color='#ef4444')
    ax.set_xlabel('Qubit #')
    ax.set_ylabel('Running QBER (%)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ════════════════════════════════════════════════════════════════
# WORKFLOW DEMONSTRATION
# ════════════════════════════════════════════════════════════════
def demonstrate_workflow():
    """Print step-by-step workflow explanation."""
    print("\n" + "=" * 70)
    print("  BB84 QKD SYSTEM WORKFLOW — PC ↔ FPGA Demo")
    print("=" * 70)
    print("""
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 1: Alice (PC) generates random bits and bases            │
  │  ─────────────────────────────────────────────────────────────  │
  │  Python script generates:                                      │
  │    • alice_data  = random 0 or 1  (the secret bit)             │
  │    • alice_basis = random 0 or 1  (Z=rectilinear or X=diag)   │
  │    • bob_basis   = random 0 or 1  (Bob's measurement basis)    │
  │                                                                 │
  │  Encodes as single UART byte: 0x80 | (data<<2|abasis<<1|bbasis)│
  └────────────────────────┬────────────────────────────────────────┘
                           │ UART TX (115200 baud)
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 2: FPGA receives command via UART RX                     │
  │  ─────────────────────────────────────────────────────────────  │
  │  uart_rx.v decodes byte → cmd_parser extracts:                 │
  │    alice_data, alice_basis, bob_basis                           │
  │  FSM transitions: WAIT_CMD → ENCODE                            │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 3: Alice module encodes qubit                            │
  │  ─────────────────────────────────────────────────────────────  │
  │  alice.v: qubit = {basis, data}                                │
  │    (0,0)→|0⟩  (0,1)→|1⟩  (1,0)→|+⟩  (1,1)→|-⟩               │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 4: OOK TX serializes qubit into optical frame            │
  │  ─────────────────────────────────────────────────────────────  │
  │  ook_tx_serializer.v: [SYNC=1][B1][B0][IDLE=0]                │
  │  Each slot = slot_width clock cycles (5-50ms adaptive)         │
  │  PWM modulates laser power (0-15 levels)                       │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 5: Gamma-Gamma FSO Channel Emulation                    │
  │  ─────────────────────────────────────────────────────────────  │
  │  gamma_gamma_channel.v:                                        │
  │    X ~ Gamma(α, 1/α)  → ROM lookup (large-scale fading)       │
  │    Y ~ Gamma(β, 1/β)  → ROM lookup (small-scale fading)       │
  │    I = X × Y >> 7     → Combined irradiance                   │
  │    if I < 38 (deep fade) → random bit output                  │
  │    else → pass signal through                                  │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 6: OOK RX deserializes received signal                  │
  │  ─────────────────────────────────────────────────────────────  │
  │  ook_rx_deserializer.v: Detect SYNC edge → sample B1,B0       │
  │  Debounced input, mid-slot sampling                            │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 7: Bob measures qubit with his basis                     │
  │  ─────────────────────────────────────────────────────────────  │
  │  bob.v: Decodes received qubit using bob_basis                 │
  │  If bases match → correct bit  |  If different → random        │
  │                                                                 │
  │  error_estimation.v:                                           │
  │    basis_match = (alice_basis == bob_basis)                     │
  │    spy_detect = basis_match AND (alice_data != bob_decoded)     │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 8: Channel Monitor + Adaptive Controller update          │
  │  ─────────────────────────────────────────────────────────────  │
  │  channel_monitor.v: Accumulates QBER, SNR over 256-qubit window│
  │  adaptive_controller.v: Adjusts mode (AGG/MOD/CON/PAUSE)      │
  │    → Changes power, basis bias, slot width, rep gap            │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 9: FPGA sends per-qubit result back to PC               │
  │  ─────────────────────────────────────────────────────────────  │
  │  per_qubit_reporter: sends ASCII response via UART TX          │
  │  @a_data,a_basis,b_basis,bob_bit,bmatch,error,irrad,...*       │
  └────────────────────────┬────────────────────────────────────────┘
                           │ UART TX (115200 baud)
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  STEP 10: PC (Bob side) receives and processes result          │
  │  ─────────────────────────────────────────────────────────────  │
  │  Python parses response, updates:                              │
  │    • Running QBER = errors / sifted_bits                       │
  │    • Sifted key accumulation                                   │
  │    • Real-time display of protocol execution                   │
  │    • Security verification (QBER < 11% threshold)              │
  └─────────────────────────────────────────────────────────────────┘
    """)


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(
        description='BB84 QKD Interactive Demo: PC ↔ FPGA',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bb84_fpga_demo.py --simulate --batch 100       # Offline test
  python bb84_fpga_demo.py --port COM29 --batch 200     # FPGA demo
  python bb84_fpga_demo.py --simulate --turb-sweep      # All 5 levels
  python bb84_fpga_demo.py --workflow                    # Show workflow
        """)
    ap.add_argument('--port', help='UART COM port (e.g. COM29, /dev/ttyUSB0)')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--batch', type=int, default=50, help='Number of qubits')
    ap.add_argument('--simulate', action='store_true', help='Offline simulation (no FPGA)')
    ap.add_argument('--turb-level', type=int, default=3, help='Turbulence level 1-5')
    ap.add_argument('--turb-sweep', action='store_true', help='Sweep all 5 levels')
    ap.add_argument('--workflow', action='store_true', help='Show workflow diagram')
    ap.add_argument('--plot', action='store_true', help='Show QBER plot after demo')
    ap.add_argument('--verbose', action='store_true', default=True)
    args = ap.parse_args()

    if args.workflow:
        demonstrate_workflow()
        return

    # ── Connect ──
    if args.simulate:
        print("  Mode: OFFLINE SIMULATION (no FPGA)")
        conn = SimulatedFPGA(turb_level=args.turb_level)
    elif args.port:
        print(f"  Mode: FPGA LIVE ({args.port} @ {args.baud} baud)")
        print(f"  Ensure: SW[9]=1 (PC input mode), SW[4]=1 (turbulence ON)")
        conn = FPGAConnection(args.port, args.baud)
    else:
        print("Error: Need --port <COM> or --simulate")
        ap.print_help()
        sys.exit(1)

    # ── Run ──
    try:
        if args.turb_sweep:
            sweep_results = run_turb_sweep(conn, args.batch, is_sim=args.simulate)
        else:
            demo = run_interactive_demo(conn, args.batch, verbose=args.verbose)
            if args.plot and demo['qber_history']:
                plot_realtime_qber(demo['qber_history'],
                                   f"QBER Evolution — Level {args.turb_level}")
    finally:
        conn.close()

    print("\n  Demo complete.\n")


if __name__ == '__main__':
    main()
