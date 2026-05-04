import sys
import time

def read_input(filepath):
    """Reads the text file and returns a list of clean lines."""
    print(f"[*] Reading data from {filepath}...")
    with open(filepath, 'r') as f:
        # Reads all lines, strips whitespace, and ignores blank lines
        lines = [line.strip() for line in f.readlines() if line.strip()]
    return lines

def solve(data):
    """
    TOMORROW'S LOGIC GOES HERE.
    'data' is just a list of strings. You will parse them into integers/lists here.
    """
    print("[*] Running optimization algorithm...")
    results = []
    
    # TODO: Write the Greedy / DP / Knapsack logic
    # Example dummy output:
    results.append("Car 1: Route A")
    results.append("Car 2: Route B")
    
    return results

def write_output(filepath, results):
    """Writes the final list of strings to the output text file."""
    print(f"[*] Writing final results to {filepath}...")
    with open(filepath, 'w') as f:
        for line in results:
            f.write(f"{line}\n")

def main():
    # Allows you to run: python script.py a_small.txt output.txt
    input_file = sys.argv[1] if len(sys.argv) > 1 else "input.txt"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "output.txt"
    
    start_time = time.time()
    
    # The exact pipeline: Read -> Solve -> Write
    raw_data = read_input(input_file)
    final_solution = solve(raw_data)
    write_output(output_file, final_solution)
    
    print(f"[+] Execution completed in {time.time() - start_time:.4f} seconds!")

if __name__ == "__main__":
    main()