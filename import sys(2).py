import sys

def parse_input(filepath):
    """Reads the original challenge data."""
    with open(filepath, 'r') as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def parse_output(filepath):
    """Reads the strategy your team's algorithm generated."""
    with open(filepath, 'r') as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def calculate_score(input_data, output_data):
    """
    TOMORROW: You map the business rules here.
    Simulate the output against the input to calculate the final score 
    and check for rule violations (e.g., exceeding fuel limits).
    """
    score = 0
    print("\n[+] --- SIMULATION START ---")
    
    # TODO: Loop through the output_data and simulate the rules
    # Example logic you might write tomorrow:
    # for action in output_data:
    #     if action breaks a rule:
    #         print(f"[!] INVALID ACTION: {action}")
    #         return 0 
    #     else:
    #         score += points_earned
    
    print("[+] --- SIMULATION COMPLETE ---\n")
    return score

def main():
    if len(sys.argv) < 3:
        print("Usage: python scorer.py <input_file.txt> <output_file.txt>")
        return

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    input_data = parse_input(input_file)
    output_data = parse_output(output_file)
    
    final_score = calculate_score(input_data, output_data)
    
    print(f"=================================")
    print(f"🏆 ESTIMATED LOCAL SCORE: {final_score}")
    print(f"=================================")

if __name__ == "__main__":
    main()