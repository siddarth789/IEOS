
from .disaster_intelligence import analyze_disaster
from .decision import decide, Policy
from .config import CLASSES


def process_satellite_observation(
    probabilities,
    segmentation_mask=None,
    transform=None,
    crs=None,
    stations=None,
    policy=None
):
    """
    Integrates disaster intelligence and onboard
    transmission decision-making.
    """

    # STEP 1: Analyze disaster
    intelligence = analyze_disaster(
        probabilities=probabilities,
        segmentation_mask=segmentation_mask,
        transform=transform,
        crs=crs,
        stations=stations
    )

    # STEP 2: Decide transmission action
    action, reason = decide(
        probs=probabilities,
        policy=policy or Policy(),
        classes=CLASSES
    )

    # STEP 3: Build integrated output
    result = {
        "system": "ROMEO-EO",
        "intelligence": intelligence,
        "downlink": {
            "action": action,
            "reason": reason
        }
    }

    return result


def main():

    import numpy as np

    probabilities = np.array([
        0.05,  # fire
        0.85,  # flood
        0.03,  # water
        0.02,  # cloud
        0.05   # land
    ])

    flood_mask = np.zeros((100, 100), dtype=np.float32)

    flood_mask[20:50, 20:50] = 1.0

    result = process_satellite_observation(
        probabilities=probabilities,
        segmentation_mask=flood_mask
    )

    print("\n===== ROMEO-EO INTEGRATED REPORT =====")

    print("Disaster:", result["intelligence"]["disaster_type"])

    print("Severity:", result["intelligence"]["severity"])

    print(
        "Coverage:",
        result["intelligence"]["scene_coverage_percent"],
        "%"
    )

    print(
        "Transmission:",
        result["downlink"]["action"]
    )

    print(
        "Reason:",
        result["downlink"]["reason"]
    )


if __name__ == "__main__":
    main()
