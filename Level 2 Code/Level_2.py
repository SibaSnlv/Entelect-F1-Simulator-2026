#!/usr/bin/env python3

import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Dict, Tuple

GRAVITY = 9.8

K_BASE = 0.0005
K_DRAG = 0.0000000015


@dataclass
class CarState:
    speed: float
    fuel: float
    tyre_life: float
    tyre_id: int
    total_time: float
    total_fuel_used: float


def parse_level_file(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_weather_multiplier(level_data: Dict[str, Any], condition_id: int):
    for cond in level_data['weather']['conditions']:
        if cond['id'] == condition_id:
            return cond['acceleration_multiplier'], cond['deceleration_multiplier']
    raise ValueError("Weather ID not found")


def get_tyre_friction(level_data, tyre_id, weather_condition):
    compound = None
    for ts in level_data['available_sets']:
        if tyre_id in ts['ids']:
            compound = ts['compound']
            break

    props = level_data['tyres']['properties'][compound]
    return props[f"{weather_condition}_friction_multiplier"]


def max_corner_speed(friction, radius, crawl):
    raw = math.sqrt(friction * GRAVITY * radius) + crawl
    return max(0.0, raw)  # FIXED (removed safety margin)


def fuel_used_segment(v0, v1, dist):
    avg = (v0 + v1) / 2
    return (K_BASE + K_DRAG * avg**2) * dist


def compute_straight_strategy(v0, length, max_speed, a, d, v_corner, throttle=1.0):
    effective_max = max_speed * throttle

    if v0 >= v_corner:
        target = v0
        brake_dist = (v0**2 - v_corner**2) / (2*d) if d > 0 else 0
        brake_dist = min(brake_dist, length)

        cruise = max(0, length - brake_dist)

        t = cruise / max(v0, 1e-6) + (v0 - v_corner)/d if d > 0 else 0

        fuel = fuel_used_segment(v0, v0, cruise) + \
               fuel_used_segment(v0, v_corner, brake_dist)

        return target, brake_dist, t, v_corner, fuel

    term = (v0**2)/(2*a) + (v_corner**2)/(2*d)
    denom = 1/(2*a) + 1/(2*d)

    v_possible = math.sqrt((length + term)/denom) if denom > 0 else effective_max
    target = min(v_possible, effective_max)

    # FIX: enforce constraints
    target = max(target, v_corner)
    if v0 > target:
        target = v0

    d_acc = (target**2 - v0**2)/(2*a) if target > v0 else 0
    d_brake = (target**2 - v_corner**2)/(2*d)
    d_cruise = max(0, length - d_acc - d_brake)

    t = (target - v0)/a if target > v0 else 0
    t += d_cruise / max(target, 1e-6)
    t += (target - v_corner)/d

    fuel = fuel_used_segment(v0, target, d_acc) + \
           fuel_used_segment(target, target, d_cruise) + \
           fuel_used_segment(target, v_corner, d_brake)

    return target, d_brake, t, v_corner, fuel


class RaceSimulator:

    def __init__(self, data):
        self.data = data
        self.car = data['car']
        self.race = data['race']
        self.track = data['track']['segments']

        start_id = self.race['starting_weather_condition_id']
        self.accel_mult, self.brake_mult = get_weather_multiplier(data, start_id)

        for cond in data['weather']['conditions']:
            if cond['id'] == start_id:
                self.weather = cond['condition']

        self.tyre_id = 1
        friction = get_tyre_friction(data, self.tyre_id, self.weather)

        self.corner_speed = {}
        for seg in self.track:
            if seg['type'] == 'corner':
                self.corner_speed[seg['id']] = max_corner_speed(
                    friction, seg['radius_m'], self.car['crawl_constant_m/s']
                )

    def simulate(self, throttle):
        state = CarState(0, self.car['initial_fuel_l'], 1, self.tyre_id, 0, 0)

        output = {"initial_tyre_id": self.tyre_id, "laps": []}

        for lap in range(1, self.race['laps']+1):
            lap_out = {"lap": lap, "segments": []}

            for i, seg in enumerate(self.track):
                length = seg['length_m']

                if seg['type'] == 'straight':

                    v_corner = 0
                    if i+1 < len(self.track) and self.track[i+1]['type'] == 'corner':
                        v_corner = self.corner_speed[self.track[i+1]['id']]

                    target, brake_dist, t, v_exit, fuel = compute_straight_strategy(
                        state.speed, length,
                        self.car['max_speed_m/s'],
                        self.car['accel_m/se2']*self.accel_mult,
                        self.car['brake_m/se2']*self.brake_mult,
                        v_corner,
                        throttle
                    )

                    lap_out["segments"].append({
                        "id": seg['id'],
                        "type": "straight",
                        "target_m/s": round(target,6),
                        # FIXED: correct distance definition
                        "brake_start_m_before_next": round(length - brake_dist,6)
                    })

                    state.speed = v_exit
                    state.total_time += t
                    state.fuel -= fuel
                    state.total_fuel_used += fuel

                else:
                    v = state.speed
                    vmax = self.corner_speed[seg['id']]

                    if v > vmax:
                        state.total_time += self.race['corner_crash_penalty_s']
                        v = self.car['crawl_constant_m/s']

                    t = length / max(v, 1e-6)
                    fuel = fuel_used_segment(state.speed, v, length)

                    state.total_time += t
                    state.fuel -= fuel
                    state.total_fuel_used += fuel
                    state.speed = v

                    lap_out["segments"].append({
                        "id": seg['id'],
                        "type": "corner"
                    })

            # PIT FIX
            pit = {"enter": False}
            if state.fuel < 30:
                pit["enter"] = True
                refuel = self.car['fuel_tank_capacity_l'] - state.fuel
                state.fuel = self.car['fuel_tank_capacity_l']

                pit["fuel_refuel_amount_1"] = round(refuel,6)

            lap_out["pit"] = pit
            output["laps"].append(lap_out)

        return output, state.total_fuel_used


def find_optimal_throttle(sim):
    cap = sim.race['fuel_soft_cap_limit_l']
    lo, hi = 0.5, 1.0
    best = lo
    best_out = None

    for _ in range(20):
        mid = (lo+hi)/2
        out, fuel = sim.simulate(mid)
        if fuel <= cap:
            best = mid
            best_out = out
            lo = mid
        else:
            hi = mid

    return best, best_out


def main():
    data = parse_level_file(sys.argv[1] if len(sys.argv)>1 else "2.txt")
    sim = RaceSimulator(data)

    throttle, result = find_optimal_throttle(sim)

    with open("level2_output.txt","w") as f:
        json.dump(result,f,indent=2)


if __name__ == "__main__":
    main()