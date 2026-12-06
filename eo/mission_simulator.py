
from dataclasses import dataclass, field
from collections import deque
from pathlib import Path
import json


@dataclass
class MissionConfig:
    initial_battery: float = 100.0
    battery_capacity: float = 100.0

    inference_cost: float = 0.15
    compression_cost: float = 0.05
    transmission_cost_per_mb: float = 0.5

    solar_charge_per_step: float = 2.0

    storage_capacity_mb: float = 512.0
    contact_steps: tuple = (3, 7, 11, 15)

    bandwidth_per_contact_mb: float = 20.0


@dataclass
class Packet:
    packet_id: int
    size_mb: float
    priority: int
    created_step: int
    status: str = "QUEUED"


@dataclass
class MissionSimulator:

    config: MissionConfig = field(
        default_factory=MissionConfig
    )

    battery: float = field(init=False)
    storage_used: float = 0.0
    queue: deque = field(default_factory=deque)

    step: int = 0
    next_packet_id: int = 1

    energy_consumed: float = 0.0
    solar_energy: float = 0.0
    total_transmitted_mb: float = 0.0

    delivered_packets: int = 0
    dropped_packets: int = 0

    mission_log: list = field(default_factory=list)

    def __post_init__(self):
        if self.config.battery_capacity <= 0:
            raise ValueError("Battery capacity must be positive.")

        if self.config.storage_capacity_mb <= 0:
            raise ValueError("Storage capacity must be positive.")

        self.battery = min(
            max(0.0, self.config.initial_battery),
            self.config.battery_capacity
        )

    def consume_energy(self, amount):

        amount = max(0.0, float(amount))

        if amount > self.battery:
            return False

        self.battery -= amount
        self.energy_consumed += amount

        return True

    def charge_solar(self):

        gain = min(
            self.config.solar_charge_per_step,
            self.config.battery_capacity - self.battery
        )

        self.battery += gain
        self.solar_energy += gain

        return gain

    def process_observation(
        self,
        action,
        size_mb=2.0,
        compressed_size_mb=None
    ):

        if not self.consume_energy(
            self.config.inference_cost
        ):
            self.mission_log.append({
                "step": self.step,
                "event": "INFERENCE_SKIPPED_LOW_BATTERY"
            })
            return False

        action = str(action).upper()

        if action not in (
            "SEND_PRIORITY",
            "SEND",
            "COMPRESS",
            "IGNORE"
        ):
            raise ValueError(f"Invalid action: {action}")

        size_mb = float(size_mb)

        if size_mb <= 0:
            raise ValueError("Packet size must be greater than zero.")

        if action == "IGNORE":
            return True

        if action == "COMPRESS":

            if not self.consume_energy(
                self.config.compression_cost
            ):
                return False

            if compressed_size_mb is not None:
                size_mb = float(compressed_size_mb)
            else:
                size_mb *= 0.25

            priority = 2

        elif action == "SEND_PRIORITY":
            priority = 0

        else:
            priority = 1

        if size_mb <= 0:
            raise ValueError("Final packet size must be positive.")

        if (
            self.storage_used + size_mb
            > self.config.storage_capacity_mb
        ):
            self.dropped_packets += 1

            self.mission_log.append({
                "step": self.step,
                "event": "PACKET_DROPPED_STORAGE_FULL",
                "size_mb": round(size_mb, 6)
            })

            return False

        packet = Packet(
            packet_id=self.next_packet_id,
            size_mb=size_mb,
            priority=priority,
            created_step=self.step
        )

        self.next_packet_id += 1

        self.queue.append(packet)
        self.storage_used += size_mb

        return True

    def ground_station_contact(self, bandwidth_mb=None):

        if self.step not in self.config.contact_steps:
            return 0.0

        if bandwidth_mb is None:
            bandwidth_mb = self.config.bandwidth_per_contact_mb

        remaining = float(bandwidth_mb)
        transmitted = 0.0

        packets = sorted(
            list(self.queue),
            key=lambda p: (p.priority, p.created_step)
        )

        for packet in packets:

            cost = (
                packet.size_mb
                * self.config.transmission_cost_per_mb
            )

            if packet.size_mb > remaining:
                continue

            if not self.consume_energy(cost):
                break

            self.queue.remove(packet)

            packet.status = "DELIVERED"

            self.storage_used -= packet.size_mb
            remaining -= packet.size_mb

            transmitted += packet.size_mb
            self.total_transmitted_mb += packet.size_mb

            self.delivered_packets += 1

        return transmitted

    def run_step(self, observations=None):

        self.step += 1

        solar_gain = self.charge_solar()

        processed = 0

        for observation in observations or []:

            if self.process_observation(
                action=observation["action"],
                size_mb=observation.get("size_mb", 2.0),
                compressed_size_mb=observation.get(
                    "compressed_size_mb"
                )
            ):
                processed += 1

        transmitted = self.ground_station_contact()

        log_entry = {
            "step": self.step,
            "battery": round(self.battery, 3),
            "solar_gain": round(solar_gain, 3),
            "storage_mb": round(self.storage_used, 3),
            "queued_packets": len(self.queue),
            "transmitted_mb": round(transmitted, 3),
            "observations_processed": processed
        }

        self.mission_log.append(log_entry)

        return log_entry

    def process_scene(self, tiles):

        observations = []

        for tile in tiles:

            full_size_mb = max(
                tile.full_bytes / (1024 * 1024),
                0.000001
            )

            compressed_size_mb = max(
                tile.small_bytes / (1024 * 1024),
                0.000001
            )

            observations.append({
                "action": tile.action,
                "size_mb": full_size_mb,
                "compressed_size_mb": compressed_size_mb
            })

        return self.run_step(observations)

    def report(self):

        return {
            "mission_steps": self.step,
            "final_battery": round(self.battery, 3),
            "energy_consumed": round(
                self.energy_consumed, 3
            ),
            "solar_energy_harvested": round(
                self.solar_energy, 3
            ),
            "total_transmitted_mb": round(
                self.total_transmitted_mb, 3
            ),
            "delivered_packets": self.delivered_packets,
            "dropped_packets": self.dropped_packets,
            "queued_packets": len(self.queue),
            "storage_used_mb": round(
                self.storage_used, 3
            ),
            "mission_log": self.mission_log
        }

    def save_report(self, output_dir="outputs"):

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        report_path = output_path / "mission_report.json"

        report_path.write_text(
            json.dumps(
                self.report(),
                indent=2,
                allow_nan=False
            ),
            encoding="utf-8"
        )

        print(f"\nMission report saved: {report_path}")

        return report_path


if __name__ == "__main__":

    simulator = MissionSimulator()

    actions = [
        "SEND_PRIORITY",
        "COMPRESS",
        "SEND",
        "IGNORE",
        "SEND_PRIORITY",
        "SEND",
        "COMPRESS",
        "SEND",
        "SEND_PRIORITY",
        "IGNORE",
        "SEND"
    ]

    for action in actions:

        result = simulator.run_step([
            {"action": action, "size_mb": 2.0}
        ])

        print(result)

    print("\nMISSION REPORT")

    print(
        json.dumps(
            simulator.report(),
            indent=2
        )
    )

    simulator.save_report()
