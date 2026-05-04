#!/usr/bin/env python3

import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

GRAVITY = 9.8

K_BASE = 0.0005
K_DRAG = 0.0000000015

K_STRAIGHT = 0.0000166
K_BRAKING = 0.0398
K_CORNER = 0.000265


@dataclass
class CarState:
    speed: float
    fuel: float
    tyre_life: float  # 0.0 .. 1.0
    tyre_id: int
    total_time: float
    total_fuel_used: float
    limp_mode: bool = False
    last_lap_times: List[float] = field(default_factory=list)


def parse_level_file(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_tyre_properties(level_data: Dict[str, Any], compound: str) -> Dict[str, Any]:
    return level_data['tyres']['properties'][compound]


class TyreInventory:

    def __init__(self, level_data: Dict[str, Any]):
        self.available_sets = level_data['available_sets']
        self.used_ids: Set[int] = set()
        self.compound_to_ids: Dict[str, List[int]] = {}
        for ts in self.available_sets:
            compound = ts['compound']
            if compound not in self.compound_to_ids:
                self.compound_to_ids[compound] = []
            self.compound_to_ids[compound].extend(ts['ids'])

    def pick_tyre(self, compound: str) -> Optional[int]:
        available = [tid for tid in self.compound_to_ids.get(compound, []) if tid not in self.used_ids]
        if not available:
            return None
        chosen = available[0]
        self.used_ids.add(chosen)
        return chosen

    def has_compound(self, compound: str) -> bool:
        return any(tid not in self.used_ids for tid in self.compound_to_ids.get(compound, []))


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

    def _get_weather_at_time(self, race_time: float) -> Dict[str, Any]:
        if race_time >= self.weather_cycle_total:
            race_time = race_time % self.weather_cycle_total
        for entry in self.weather_schedule:
            if race_time < entry['end_time']:
                return entry.copy()
        return self.weather_schedule[-1].copy()

    def _best_compound_for_weather(self, condition: str) -> str:
        if condition == 'heavy_rain':
            return 'Wet'
        elif condition == 'light_rain':
            return 'Intermediate'
        else:
            return 'Soft'  # best dry grip

    def _get_compound_for_id(self, tyre_id: int) -> str:
        for ts in self.data['available_sets']:
            if tyre_id in ts['ids']:
                return ts['compound']
        raise ValueError(f"Tyre ID {tyre_id} not found in available_sets.")

    def _get_degradation_rate(self, compound: str, weather_condition: str) -> float:
        props = get_tyre_properties(self.data, compound)
        key = f"{weather_condition}_degradation"
        return props[key]

    def _tyre_friction(self, tyre_id: int, tyre_life: float, weather_condition: str) -> float:
        compound = self._get_compound_for_id(tyre_id)

        base_friction = {
            'Soft': 1.8,
            'Medium': 1.7,
            'Hard': 1.6,
            'Intermediate': 1.2,
            'Wet': 1.1
        }[compound]

        props = get_tyre_properties(self.data, compound)
        mult = props[f"{weather_condition}_friction_multiplier"]
        degradation = 1.0 - tyre_life
        return (base_friction - degradation) * mult

    def _max_corner_speed(self, tyre_id: int, tyre_life: float, weather_condition: str,
                          corner_radius: float) -> float:
        friction = self._tyre_friction(tyre_id, tyre_life, weather_condition)
        raw = math.sqrt(friction * GRAVITY * corner_radius) + self.car['crawl_constant_m/s']
        # FIXED: Increased safety margin to 1.5 to combat degradation drift during braking zones
        return max(0.0, raw - 1.5)

    def fuel_used_segment(self, v0: float, v1: float, distance: float) -> float:
        avg_speed = (v0 + v1) / 2.0
        return (K_BASE + K_DRAG * (avg_speed ** 2)) * distance

    def compute_straight_strategy(
            self,
            v0: float,
            length: float,
            max_speed: float,
            a: float,
            d: float,
            v_corner: float,
            throttle: float = 1.0
    ) -> Tuple[float, float, float, float, float, float, float]:

        effective_max = max_speed * throttle

        if v0 >= v_corner:
            target = v0
            brake_dist = (v0 ** 2 - v_corner ** 2) / (2 * d) if d > 0 else 0.0
            if brake_dist > length:
                brake_dist = length
            cruise_dist = max(0.0, length - brake_dist)
            t_cruise = cruise_dist / v0 if v0 > 0 else 0.0
            t_brake = (v0 - v_corner) / d if d > 0 else 0.0
            total_time = t_cruise + t_brake
            fuel_cruise = self.fuel_used_segment(v0, v0, cruise_dist)
            fuel_brake = self.fuel_used_segment(v0, v_corner, brake_dist)
            fuel_used = fuel_cruise + fuel_brake

            wear_cruise = cruise_dist * K_STRAIGHT
            wear_brake = max(0.0, (((v0 / 100.0) ** 2) - ((v_corner / 100.0) ** 2)) * K_BRAKING)
            return target, brake_dist, total_time, v_corner, fuel_used, wear_cruise, wear_brake

        term = (v0 ** 2) / (2 * a) + (v_corner ** 2) / (2 * d)
        denom = 1.0 / (2 * a) + 1.0 / (2 * d)
        v_max_possible = math.sqrt((length + term) / denom) if denom > 0 else effective_max
        target = min(v_max_possible, effective_max)

        d_accel = (target ** 2 - v0 ** 2) / (2 * a) if target > v0 else 0.0
        d_brake = (target ** 2 - v_corner ** 2) / (2 * d)
        d_cruise = max(0.0, length - d_accel - d_brake)

        t_accel = (target - v0) / a if target > v0 else 0.0
        t_cruise = d_cruise / target if target > 0 else 0.0
        t_brake = (target - v_corner) / d

        total_time = t_accel + t_cruise + t_brake

        fuel_accel = self.fuel_used_segment(v0, target, d_accel) if d_accel > 0 else 0.0
        fuel_cruise = self.fuel_used_segment(target, target, d_cruise) if d_cruise > 0 else 0.0
        fuel_brake = self.fuel_used_segment(target, v_corner, d_brake)
        fuel_used = fuel_accel + fuel_cruise + fuel_brake

        wear_accel = d_accel * K_STRAIGHT
        wear_cruise = d_cruise * K_STRAIGHT
        wear_brake = max(0.0, (((target / 100.0) ** 2) - ((v_corner / 100.0) ** 2)) * K_BRAKING)
        total_wear_straight = wear_accel + wear_cruise
        return target, d_brake, total_time, v_corner, fuel_used, total_wear_straight, wear_brake

    def simulate(self, throttle: float) -> Tuple[Dict[str, Any], float]:
        self.inventory = TyreInventory(self.data)
        start_weather = self._get_weather_at_time(0.0)
        best_start_compound = self._best_compound_for_weather(start_weather['condition'])
        initial_tyre_id = self.inventory.pick_tyre(best_start_compound)
        if initial_tyre_id is None:
            raise RuntimeError("No suitable tyre available at start!")

        max_speed = self.car['max_speed_m/s']
        crawl_constant = self.car['crawl_constant_m/s']
        limp_constant = self.car['limp_constant_m/s']
        crash_penalty = self.race['corner_crash_penalty_s']
        fuel_tank_capacity = self.car['fuel_tank_capacity_l']
        base_pit_time = self.race['base_pit_stop_time_s']
        tyre_swap_time = self.race['pit_tyre_swap_time_s']
        refuel_rate = self.race['pit_refuel_rate_l/s']
        pit_exit_speed = self.race['pit_exit_speed_m/s']

        output = {
            "initial_tyre_id": initial_tyre_id,
            "laps": []
        }

        state = CarState(
            speed=0.0,
            fuel=self.car['initial_fuel_l'],
            tyre_life=1.0,
            tyre_id=initial_tyre_id,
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
                compound = self._get_compound_for_id(state.tyre_id)

                if state.limp_mode:
                    state.speed = limp_constant
                    seg_time = length / limp_constant
                    fuel_used = self.fuel_used_segment(limp_constant, limp_constant, length)
                    state.total_time += seg_time
                    state.fuel -= fuel_used
                    state.total_fuel_used += fuel_used
                    if seg_type == 'straight':
                        lap_actions["segments"].append({
                            "id": seg_id,
                            "type": "straight",
                            "target_m/s": limp_constant,
                            "brake_start_m_before_next": 0.0
                        })
                    else:
                        lap_actions["segments"].append({"id": seg_id, "type": "corner"})
                    continue

                if seg_type == 'straight':
                    min_v_corner = float('inf')
                    lookahead_idx = seg_idx + 1
                    while lookahead_idx < len(self.track_segments):
                        look_seg = self.track_segments[lookahead_idx]
                        if look_seg['type'] == 'corner':
                            safe_speed = self._max_corner_speed(state.tyre_id, state.tyre_life, weather['condition'],
                                                                look_seg['radius_m'])
                            min_v_corner = min(min_v_corner, safe_speed)
                            lookahead_idx += 1
                        else:
                            break

                    v_corner = min_v_corner if min_v_corner != float('inf') else 0.0

                    accel = self.car['accel_m/se2'] * weather['accel_mult']
                    brake = self.car['brake_m/se2'] * weather['brake_mult']

                    (target, brake_dist, seg_time, exit_speed,
                     fuel_used, wear_straight, wear_brake) = self.compute_straight_strategy(
                        v0=state.speed,
                        length=length,
                        max_speed=max_speed,
                        a=accel,
                        d=brake,
                        v_corner=v_corner,
                        throttle=throttle
                    )

                    deg_rate = self._get_degradation_rate(compound, weather['condition'])
                    tyre_wear = (wear_straight + wear_brake) * deg_rate
                    state.tyre_life = max(0.0, state.tyre_life - tyre_wear)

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
                    v_max_safe = self._max_corner_speed(state.tyre_id, state.tyre_life, weather['condition'],
                                                        seg['radius_m'])
                    v_entry = state.speed

                    if v_entry > v_max_safe:
                        state.total_time += crash_penalty
                        deg_rate = self._get_degradation_rate(compound, weather['condition'])
                        wear_corner = K_CORNER * (v_entry ** 2 / seg['radius_m']) * deg_rate
                        state.tyre_life = max(0.0, state.tyre_life - 0.1 - wear_corner)

                        state.speed = crawl_constant
                        seg_time = length / crawl_constant
                        fuel_used = self.fuel_used_segment(v_entry, crawl_constant, length)
                    else:
                        seg_time = length / v_entry
                        fuel_used = self.fuel_used_segment(v_entry, v_entry, length)
                        deg_rate = self._get_degradation_rate(compound, weather['condition'])
                        wear_corner = K_CORNER * (v_entry ** 2 / seg['radius_m']) * deg_rate
                        state.tyre_life = max(0.0, state.tyre_life - wear_corner)

                    state.total_time += seg_time
                    state.fuel -= fuel_used
                    state.total_fuel_used += fuel_used

                    lap_actions["segments"].append({"id": seg_id, "type": "corner"})

                if state.fuel <= 0.0 or state.tyre_life <= 0.0:
                    state.limp_mode = True
                    state.fuel = max(0.0, state.fuel)

            lap_duration = state.total_time - lap_start_time
            state.last_lap_times.append(lap_duration)
            if len(state.last_lap_times) > 3:
                state.last_lap_times.pop(0)

            avg_lap_time = sum(state.last_lap_times) / len(state.last_lap_times) if state.last_lap_times else 90.0
            future_time = state.total_time + avg_lap_time
            future_weather = self._get_weather_at_time(future_time)

            pit_needed = False
            refuel_amount = 0.0
            new_tyre_id = None

            best_future_compound = self._best_compound_for_weather(future_weather['condition'])
            current_compound = self._get_compound_for_id(state.tyre_id)

            need_fuel = state.fuel < 30.0
            need_tyre_change = (
                    state.tyre_life < 0.15 or
                    state.limp_mode or
                    (best_future_compound != current_compound and self.inventory.has_compound(best_future_compound))
            )

            if need_fuel or need_tyre_change:
                pit_needed = True
                if need_fuel:
                    refuel_amount = min(fuel_tank_capacity, (fuel_tank_capacity - state.fuel) + 3.0)

                if need_tyre_change:
                    target_compound = best_future_compound
                    new_tyre_id = self.inventory.pick_tyre(target_compound)
                    if new_tyre_id is None:
                        for comp in ['Soft', 'Medium', 'Hard', 'Intermediate', 'Wet']:
                            new_tyre_id = self.inventory.pick_tyre(comp)
                            if new_tyre_id:
                                break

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

                if state.fuel > 0.0 and state.tyre_life > 0.0:
                    state.limp_mode = False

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

    lo, hi = 0.1, 1.0
    best_output = None
    best_throttle = lo
    best_fuel = 0.0

    for _ in range(15):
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
        input_file = "4.txt"
    else:
        input_file = sys.argv[1]
    if len(sys.argv) < 3:
        output_file = "level4_output.txt"
    else:
        output_file = sys.argv[2]

    print(f"Loading Level 4 data from {input_file} ...")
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