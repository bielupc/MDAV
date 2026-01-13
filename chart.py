import subprocess
import re
import matplotlib.pyplot as plt
import os

def run_mdav_and_extract_L(k):
    """Run mdav executable with given k and extract L value from output"""
    try:
        result = subprocess.run(['./mdav', str(k)], capture_output=True, text=True)
        l_match = re.search(r'L:\s*([\d.e-]+)', result.stdout)
        return float(l_match.group(1)) if l_match else None
    except Exception as e:
        print(f"Error running mdav with k={k}: {e}")
        return None

def main():
    k_range = range(2, 16)
    k_values, L_values = [], []

    print("Running MDAV for k=2 to k=15...")
    for k in k_range:
        print(f"Running k={k}...")
        L = run_mdav_and_extract_L(k)
        if L is not None:
            k_values.append(k)
            L_values.append(L)
            print(f"k={k}, L={L}")

    if not L_values:
        print("No data collected. Check if mdav executable exists.")
        return

    # Create plot
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, L_values, 'bo-', linewidth=2, markersize=6)
    plt.xlabel('k (anonymity parameter)')
    plt.ylabel('L (Information Loss)')
    plt.title('Information Loss (L) vs Anonymity Parameter (k)')
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)

    if max(L_values) < 0.001:
        plt.ticklabel_format(axis='y', style='scientific', scilimits=(0,0))

    plt.tight_layout()
    plt.savefig('L_vs_k.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\nPlot saved as 'L_vs_k.png'")
    print(f"Data points: {len(k_values)}")

if __name__ == "__main__":
    main()
