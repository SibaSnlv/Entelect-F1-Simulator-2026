#!/usr/bin/env python3

import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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
    last_lap_times: List[float] = field(default_factory=list)


def parse_level_file(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_weather_multipliers(level_data: Dict[str, Any], condition_id: int) -> Tuple[float, float]:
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
        raise ValueError(f"Tyre ID {tyre_id} not found.")

    props = level_data['tyres']['properties'][compound_name]
    key = f"{weather_condition}_friction_multiplier"
    if key not in props:
        raise KeyError(f"Missing friction key '{key}' for {compound_name}")
    return props[key]


def max_corner_speed(tyre_friction: float, corner_radius: float, crawl_constant: float) -> float:
    raw = math.sqrt(tyre_friction * GRAVITY * corner_radius) + crawl_constant
    return max(0.0, raw - 1.5)


def fuel_used_segment(v0: float, v1: float, distance: float) -> float:
    avg_speed = (v0 + v1) / 2.0
    return (K_BASE + K_DRAG * (avg_speed ** 2)) * distance


def compute_straight_strategy(
    v0: float,
    length: float,
    max_speed: float,
    a: float,
    d: float,
    v_corner: float,
    throttle: float = 1.0
) -> Tuple[float, float, float, float, float]:

    effective_max = max_speed * throttle

    if v0 >= v_corner:
        target = v0
        brake_dist = (v0**2 - v_corner**2) / (2 * d) if d > 0 else 0.0
        if brake_dist > length:
            brake_dist = length
        cruise_dist = max(0.0, length - brake_dist)
        t_cruise = cruise_dist / v0
        t_brake = (v0 - v_corner) / d if d > 0 else 0.0
        total_time = t_cruise + t_brake
        fuel_cruise = fuel_used_segment(v0, v0, cruise_dist)
        fuel_brake = fuel_used_segment(v0, v_corner, brake_dist)
        fuel_used = fuel_cruise + fuel_brake
        return target, brake_dist, total_time, v_corner, fuel_used

    term = (v0**2) / (2 * a) + (v_corner**2) / (2 * d)
    denom = 1.0 / (2 * a) + 1.0 / (2 * d)
    v_max_possible = math.sqrt((length + term) / denom) if denom > 0 else effective_max

    target = min(v_max_possible, effective_max)

    d_accel = (target**2 - v0**2) / (2 * a) if target > v0 else 0.0
    d_brake = (target**2 - v_corner**2) / (2 * d)
    d_cruise = max(0.0, length - d_accel - d_brake)

    t_accel = (target - v0) / a if target > v0 else 0.0
    t_cruise = d_cruise / target if target > 0 else 0.0
    t_brake = (target - v_corner) / d

    total_time = t_accel + t_cruise + t_brake

    fuel_accel = fuel_used_segment(v0, target, d_accel) if d_accel > 0 else 0.0
    fuel_cruise = fuel_used_segment(target, target, d_cruise) if d_cruise > 0 else 0.0
    fuel_brake = fuel_used_segment(target, v_corner, d_brake)
    fuel_used = fuel_accel + fuel_cruise + fuel_brake

    return target, d_brake, total_time, v_corner, fuel_used


class RaceSimulator:
    def __init__(self, level_data: Dict[str, Any]):
        self.data = level_data
        self.car = level_data['car']
        self.race = level_data['race']
        self.track_segments = level_data['track']['segments']
        self.total_laps = self.race['laps']

        self.weather_schedule = []
        cum_time = 0.0
        conditions = level_data['weather']['conditions']
        for cond in conditions:
            cum_time += cond['duration_s']
            self.weather_schedule.append({
                'end_time': cum_time,
                'id': cond['id'],
                'condition': cond['condition'],
                'accel_mult': cond['acceleration_multiplier'],
                'brake_mult': cond['deceleration_multiplier']
            })
        self.weather_cycle_total = cum_time

        start_id = self.race['starting_weather_condition_id']
        self.current_weather = self._get_weather_by_id(start_id)

        self.initial_tyre_id = self._pick_tyre_for_weather(self.current_weather['condition'])

    def _get_weather_by_id(self, condition_id: int) -> Dict[str, Any]:
        for entry in self.weather_schedule:
            if entry['id'] == condition_id:
                return entry.copy()
        raise ValueError(f"Weather ID {condition_id} not found.")

    def _get_weather_at_time(self, race_time: float) -> Dict[str, Any]:

        if race_time >= self.weather_cycle_total:
            race_time = race_time % self.weather_cycle_total
        for entry in self.weather_schedule:
            if race_time < entry['end_time']:
                return entry.copy()
        return self.weather_schedule[-1].copy()

    def _pick_tyre_for_weather(self, condition: str) -> int:

        if condition == 'heavy_rain':
            pref = 'Wet'
        elif condition == 'light_rain':
            pref = 'Intermediate'
        else:
            pref = 'Soft'
        for tyre_set in self.data['available_sets']:
            if tyre_set['compound'] == pref:
                return tyre_set['ids'][0]
        return self.data['available_sets'][0]['ids'][0]

    def _max_corner_speed_for_weather(self, corner_radius: float, weather: Dict[str, Any], tyre_id: int) -> float:

        friction = get_tyre_friction(self.data, tyre_id, weather['condition'])
        return max_corner_speed(friction, corner_radius, self.car['crawl_constant_m/s'])

    def simulate(self, throttle: float) -> Tuple[Dict[str, Any], float]:
        max_speed = self.car['max_speed_m/s']
        crawl_constant = self.car['crawl_constant_m/s']
        crash_penalty = self.race['corner_crash_penalty_s']
        fuel_tank_capacity = self.car['fuel_tank_capacity_l']
        base_pit_time = self.race['base_pit_stop_time_s']
        tyre_swap_time = self.race['pit_tyre_swap_time_s']
        refuel_rate = self.race['pit_refuel_rate_l/s']
        pit_exit_speed = self.race['pit_exit_speed_m/s']

        output = {
            "initial_tyre_id": self.initial_tyre_id,
            "laps": []
        }

        state = CarState(
            speed=0.0,
            fuel=self.car['initial_fuel_l'],
            tyre_life=1.0,
            tyre_id=self.initial_tyre_id,
            total_time=0.0,
            total_fuel_used=0.0
        )

        for lap_idx in range(1, self.total_laps + 1):
            lap_start_time = state.total_time
            lap_actions = {
                "lap": lap_idx,
                "segments": []
            }

            for seg_idx, seg in enumerate(self.track_segments):
                seg_id = seg['id']
                seg_type = seg['type']
                length = seg['length_m']

                weather = self._get_weather_at_time(state.total_time)
                accel = self.car['accel_m/se2'] * weather['accel_mult']
                brake = self.car['brake_m/se2'] * weather['brake_mult']

                if seg_type == 'straight':

                    min_v_corner = float('inf')
                    lookahead_idx = seg_idx + 1
                    while lookahead_idx < len(self.track_segments):
                        look_seg = self.track_segments[lookahead_idx]
                        if look_seg['type'] == 'corner':
                            safe_speed = self._max_corner_speed_for_weather(
                                look_seg['radius_m'], weather, state.tyre_id
                            )
                            if safe_speed < min_v_corner:
                                min_v_corner = safe_speed
                            lookahead_idx += 1
                        else:
                            break

                    if min_v_corner != float('inf'):
                        v_corner = min_v_corner
                        target, brake_dist, seg_time, exit_speed, fuel_used = compute_straight_strategy(
                            v0=state.speed,
                            length=length,
                            max_speed=max_speed,
                            a=accel,
                            d=brake,
                            v_corner=v_corner,
                            throttle=throttle
                        )
                    else:
                        effective_max = max_speed * throttle
                        d_accel = (effective_max**2 - state.speed**2) / (2 * accel)
                        if d_accel >= length:
                            v_max_reach = math.sqrt(state.speed**2 + 2 * accel * length)
                            t_accel = (v_max_reach - state.speed) / accel
                            seg_time = t_accel
                            target = v_max_reach
                            brake_dist = 0.0
                            exit_speed = v_max_reach
                            fuel_used = fuel_used_segment(state.speed, v_max_reach, length)
                        else:
                            t_accel = (effective_max - state.speed) / accel
                            d_cruise = length - d_accel
                            t_cruise = d_cruise / effective_max
                            seg_time = t_accel + t_cruise
                            target = effective_max
                            brake_dist = 0.0
                            exit_speed = effective_max
                            fuel_accel = fuel_used_segment(state.speed, effective_max, d_accel)
                            fuel_cruise = fuel_used_segment(effective_max, effective_max, d_cruise)
                            fuel_used = fuel_accel + fuel_cruise

                    lap_actions["segments"].append({
                        "id": seg_id,
                        "type": "straight",
                        "target_m/s": round(target, 6),
                        "brake_start_m_before_next": round(brake_dist, 6)
                    })

                    state.speed = exit_speed
                    state.total_time += seg_time
                    state.fuel -= fuel_used
                    state.total_fuel_used += fuel_used

                else:
                    v_max_safe = self._max_corner_speed_for_weather(seg['radius_m'], weather, state.tyre_id)
                    v_entry = state.speed

                    if v_entry > v_max_safe:
                        state.total_time += crash_penalty
                        state.tyre_life = max(0.0, state.tyre_life - 0.1)
                        state.speed = crawl_constant
                        seg_time = length / crawl_constant
                        fuel_used = fuel_used_segment(v_entry, crawl_constant, length)
                    else:
                        seg_time = length / v_entry
                        fuel_used = fuel_used_segment(v_entry, v_entry, length)

                    state.total_time += seg_time
                    state.fuel -= fuel_used
                    state.total_fuel_used += fuel_used

                    lap_actions["segments"].append({
                        "id": seg_id,
                        "type": "corner"
                    })

            lap_duration = state.total_time - lap_start_time
            state.last_lap_times.append(lap_duration)
            if len(state.last_lap_times) > 3:
                state.last_lap_times.pop(0)

            avg_lap_time = sum(state.last_lap_times) / len(state.last_lap_times) if state.last_lap_times else 90.0
            future_time = state.total_time + avg_lap_time
            future_weather = self._get_weather_at_time(future_time)

            need_fuel = state.fuel < 30.0
            refuel_amount = 0.0
            if need_fuel:
                refuel_amount = min(fuel_tank_capacity, (fuel_tank_capacity - state.fuel) + 3.0)

            current_weather = self._get_weather_at_time(state.total_time)
            need_tyre_change = (future_weather['condition'] != current_weather['condition'] and
                                self._pick_tyre_for_weather(future_weather['condition']) != state.tyre_id)
            new_tyre_id = None
            if need_tyre_change:
                new_tyre_id = self._pick_tyre_for_weather(future_weather['condition'])

            pit_needed = False
            if need_fuel and refuel_amount > 0:
                pit_needed = True
            if need_tyre_change and new_tyre_id is not None:
                pit_needed = True

            if pit_needed:
                pit_time = base_pit_time
                if refuel_amount > 0:
                    pit_time += refuel_amount / refuel_rate
                if new_tyre_id is not None:
                    pit_time += tyre_swap_time
                    state.tyre_id = new_tyre_id
                    state.tyre_life = 1.0
                if refuel_amount > 0:
                    state.fuel = fuel_tank_capacity
                state.total_time += pit_time
                state.speed = pit_exit_speed

            lap_actions["pit"] = {"enter": pit_needed}
            if pit_needed:
                if new_tyre_id is not None:
                    lap_actions["pit"]["tyre_set_id"] = new_tyre_id
                if refuel_amount > 0:
                    lap_actions["pit"]["refuel_l"] = round(refuel_amount, 6)

            output["laps"].append(lap_actions)

        return output, state.total_fuel_used


def find_optimal_throttle(simulator: RaceSimulator) -> Tuple[float, Dict[str, Any], float]:
    soft_cap = simulator.race['fuel_soft_cap_limit_l']
    lo, hi = 0.5, 1.0
    best_output = None
    best_throttle = lo
    best_fuel = 0.0

    for _ in range(20):
        mid = (lo + hi) / 2.0
        output, fuel_used = simulator.simulate(mid)
        if fuel_used <= soft_cap:
            best_throttle = mid
            best_output = output
            best_fuel = fuel_used
            lo = mid
        else:
            hi = mid

    final_output, final_fuel = simulator.simulate(best_throttle)
    return best_throttle, final_output, final_fuel


def main():
    if len(sys.argv) < 2:
        input_file = "3.txt"
    else:
        input_file = sys.argv[1]
    if len(sys.argv) < 3:
        output_file = "level3_output.txt"
    else:
        output_file = sys.argv[2]

    print(f"Loading Level 3 data from {input_file} ...")
    level_data = parse_level_file(input_file)

    simulator = RaceSimulator(level_data)
    print(f"Fuel soft cap: {simulator.race['fuel_soft_cap_limit_l']} L")
    print("Searching for optimal throttle factor ...")
    throttle, result, fuel_used = find_optimal_throttle(simulator)

    print(f"Optimal throttle: {throttle:.4f}")
    print(f"Total fuel used: {fuel_used:.2f} L")
    print("Simulation complete.")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f"Output written to {output_file}")


if __name__ == "__main__":
    main()