#!/usr/bin/env python3

import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

GRAVITY = 9.8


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


def get_weather_multiplier(level_data: Dict[str, Any], condition_id: int) -> Tuple[float, float]:

    conditions = level_data['weather']['conditions']
    for cond in conditions:
        if cond['id'] == condition_id:
            return cond['acceleration_multiplier'], cond['deceleration_multiplier']
    raise ValueError(f"Weather condition ID {condition_id} not found.")


def get_tyre_friction(level_data: Dict[str, Any], tyre_id: int, weather_condition: str) -> float:

    compound_name = None
    for tyre_set in level_data['available_sets']:
        if tyre_id in tyre_set['ids']:
            compound_name = tyre_set['compound']
            break
    if compound_name is None:
        raise ValueError(f"Tyre ID {tyre_id} not found in available_sets.")

    props = level_data['tyres']['properties'][compound_name]
    key = f"{weather_condition}_friction_multiplier"
    if key not in props:
        raise KeyError(f"Missing friction multiplier key '{key}' for compound {compound_name}")
    return props[key]


def max_corner_speed(tyre_friction: float, corner_radius: float, crawl_constant: float) -> float:

    raw = math.sqrt(tyre_friction * GRAVITY * corner_radius) + crawl_constant
    return max(0.0, raw - 1.5)


def compute_straight_strategy(
    v0: float,
    length: float,
    max_speed: float,
    a: float,
    d: float,
    v_corner: float
) -> Tuple[float, float, float, float]:

    if v0 >= v_corner:
        target = v0
        brake_dist = (v0**2 - v_corner**2) / (2 * d) if d > 0 else 0.0
        if brake_dist > length:
            brake_dist = length
        cruise_dist = max(0.0, length - brake_dist)
        t_cruise = cruise_dist / v0
        t_brake = (v0 - v_corner) / d if d > 0 else 0.0
        total_time = t_cruise + t_brake
        return target, brake_dist, total_time, v_corner

    term = (v0**2) / (2 * a) + (v_corner**2) / (2 * d)
    denom = 1.0 / (2 * a) + 1.0 / (2 * d)
    v_max_possible = math.sqrt((length + term) / denom) if denom > 0 else max_speed

    target = min(v_max_possible, max_speed)

    d_accel = (target**2 - v0**2) / (2 * a) if target > v0 else 0.0
    d_brake = (target**2 - v_corner**2) / (2 * d)
    d_cruise = max(0.0, length - d_accel - d_brake)

    t_accel = (target - v0) / a if target > v0 else 0.0
    t_cruise = d_cruise / target if target > 0 else 0.0
    t_brake = (target - v_corner) / d

    total_time = t_accel + t_cruise + t_brake
    brake_dist = d_brake

    return target, brake_dist, total_time, v_corner


def simulate_level1(level_data: Dict[str, Any]) -> Dict[str, Any]:
    car_data = level_data['car']
    race_data = level_data['race']
    track_segments = level_data['track']['segments']
    total_laps = race_data['laps']

    max_speed = car_data['max_speed_m/s']
    accel_base = car_data['accel_m/se2']
    brake_base = car_data['brake_m/se2']
    crawl_constant = car_data['crawl_constant_m/s']
    crash_penalty = race_data['corner_crash_penalty_s']

    start_weather_id = race_data['starting_weather_condition_id']
    accel_mult, brake_mult = get_weather_multiplier(level_data, start_weather_id)
    weather_condition_str = None
    for cond in level_data['weather']['conditions']:
        if cond['id'] == start_weather_id:
            weather_condition_str = cond['condition']
            break
    if weather_condition_str is None:
        weather_condition_str = 'dry'

    initial_tyre_id = 1
    tyre_friction = get_tyre_friction(level_data, initial_tyre_id, weather_condition_str)

    output = {
        "initial_tyre_id": initial_tyre_id,
        "laps": []
    }

    state = CarState(
        speed=0.0,
        fuel=car_data['initial_fuel_l'],
        tyre_life=1.0,
        tyre_id=initial_tyre_id,
        total_time=0.0,
        total_fuel_used=0.0
    )

    corner_max_speed = {}
    for seg in track_segments:
        if seg['type'] == 'corner':
            radius = seg['radius_m']
            v_max = max_corner_speed(tyre_friction, radius, crawl_constant)
            corner_max_speed[seg['id']] = v_max

    for lap_idx in range(1, total_laps + 1):
        lap_actions = {
            "lap": lap_idx,
            "segments": []
        }

        for seg_idx, seg in enumerate(track_segments):
            seg_id = seg['id']
            seg_type = seg['type']
            length = seg['length_m']

            if seg_type == 'straight':
                min_v_corner = float('inf')
                lookahead_idx = seg_idx + 1
                while lookahead_idx < len(track_segments):
                    look_seg = track_segments[lookahead_idx]
                    if look_seg['type'] == 'corner':
                        safe_speed = corner_max_speed[look_seg['id']]
                        if safe_speed < min_v_corner:
                            min_v_corner = safe_speed
                        lookahead_idx += 1
                    else:
                        break

                if min_v_corner != float('inf'):
                    v_corner = min_v_corner
                    target, brake_dist, seg_time, exit_speed = compute_straight_strategy(
                        v0=state.speed,
                        length=length,
                        max_speed=max_speed,
                        a=accel_base * accel_mult,
                        d=brake_base * brake_mult,
                        v_corner=v_corner
                    )
                else:
                    # No corner ahead – accelerate to max speed if possible
                    d_accel = (max_speed**2 - state.speed**2) / (2 * accel_base * accel_mult)
                    if d_accel >= length:
                        v_max_reach = math.sqrt(state.speed**2 + 2 * accel_base * accel_mult * length)
                        t_accel = (v_max_reach - state.speed) / (accel_base * accel_mult)
                        seg_time = t_accel
                        target = v_max_reach
                        brake_dist = 0.0
                        exit_speed = v_max_reach
                    else:
                        t_accel = (max_speed - state.speed) / (accel_base * accel_mult)
                        d_cruise = length - d_accel
                        t_cruise = d_cruise / max_speed
                        seg_time = t_accel + t_cruise
                        target = max_speed
                        brake_dist = 0.0
                        exit_speed = max_speed

                lap_actions["segments"].append({
                    "id": seg_id,
                    "type": "straight",
                    "target_m/s": round(target, 6),
                    "brake_start_m_before_next": round(brake_dist, 6)
                })

                state.speed = exit_speed
                state.total_time += seg_time

            else:
                v_entry = state.speed
                v_max_safe = corner_max_speed[seg_id]

                if v_entry > v_max_safe:
                    state.total_time += crash_penalty
                    state.tyre_life = max(0.0, state.tyre_life - 0.1)
                    state.speed = crawl_constant
                    seg_time = length / crawl_constant
                else:
                    seg_time = length / v_entry
                state.total_time += seg_time

                lap_actions["segments"].append({
                    "id": seg_id,
                    "type": "corner"
                })

        lap_actions["pit"] = {"enter": False}
        output["laps"].append(lap_actions)

    return output


def main():
    if len(sys.argv) < 2:
        input_file = "1.txt"
    else:
        input_file = sys.argv[1]

    if len(sys.argv) < 3:
        output_file = "level1_output.txt"
    else:
        output_file = sys.argv[2]

    print(f"Loading Level 1 data from {input_file} ...")
    level_data = parse_level_file(input_file)

    print("Simulating race ...")
    result = simulate_level1(level_data)

    print(f"Writing output to {output_file} ...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()