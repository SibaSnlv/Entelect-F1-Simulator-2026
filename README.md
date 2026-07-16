# Entelect University Cup 2026 - Deterministic F1 Race Simulator

**Result:** Placed in the Top 100 out of hundreds of teams during a 12-hour high-pressure hackathon.

## Project Overview
While, working with a team, we built a continuous, deterministic physics engine in Python to simulate an F1 race. The goal was to output a precise JSON lap-by-lap strategy that maximized race time while managing fuel soft-caps, dynamic weather conditions, and tyre degradation. 

*Note: We coded, and deployed this entire solution independently within the 6-hour hackathon time limit.*

## The Business & Technical Logic
As the difficulty scaled from Level 1 to Level 4, the physics engine required advanced logic to prevent the car from crashing or entering "Limp Mode":
* **Dynamic Weather & State Management:** Implemented a moving-average lap time predictor to forecast weather changes, allowing the car to make preemptive pit stops for the optimal tyre compound.
* **Algorithmic Fuel Optimization:** Added a binary-search algorithm to find the absolute mathematically perfect throttle percentage (e.g., 0.8413) to finish the race just under the fuel limit.
* **Continuous Lookahead Loop:** Replaced basic next-segment checks with a `while` loop that scanned ahead for consecutive corners, ensuring the car decelerated safely through compound braking zones.
* **Floating-Point Physics Buffers:** Adjusted mathematical boundaries to account for grip-loss drift during heavy braking, preventing catastrophic tyre blowouts.

## Tech Stack
* **Language:** Python 3
* **Concepts:** Physics Simulation, Binary Search Algorithms, Dynamic Programming, JSON Data Parsing, State Management.

## How to Run
```bash
python Level_4.py 4.txt level4_output.txt
