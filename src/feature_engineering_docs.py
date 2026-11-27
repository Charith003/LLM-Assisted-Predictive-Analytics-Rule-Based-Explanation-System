"""
Feature Engineering Documentation
===================================
LLM-Assisted Predictive Analytics & Rule-Based Explanation System for Slope Failure

This module documents every engineered feature: formula, inputs, units,
engineering interpretation, mathematical assumptions, and known limitations.

For the executable implementation see: src/data/preprocessing.py
"""

FEATURE_ENGINEERING_DOCS = [
    {
        "name": "powder_factor",
        "formula": "total_charge_kg / (hole_depth_m * num_holes)",
        "input_columns": ["total_charge_kg", "hole_depth_m", "num_holes"],
        "output_units": "kg per metre of drilled hole",
        "engineering_interpretation": (
            "Charge per unit drilling length. Represents the explosive energy "
            "applied per metre of borehole. Higher values indicate more intensive "
            "blasting that can increase ground vibration, flyrock risk, and slope "
            "destabilisation. A primary energy indicator in blast design assessment."
        ),
        "mathematical_assumptions": [
            "All holes have equal depth (approximation; in practice depth varies).",
            "Denominator is clipped to >= 1e-6 to prevent division by zero.",
            "Formula differs from bulk powder factor (kg/m³) — does not account for burden and spacing.",
        ],
        "potential_limitations": [
            "Does not distinguish between different explosive types or energy levels.",
            "May over-estimate energy if multiple delays fire different numbers of holes.",
            "Not a standard industry powder factor definition — treat as a proxy only.",
        ],
        "references": ["Jimeno et al., Drilling and Blasting of Rocks, 1995"],
    },
    {
        "name": "burden_spacing_ratio",
        "formula": "burden_m / spacing_m",
        "input_columns": ["burden_m", "spacing_m"],
        "output_units": "dimensionless ratio",
        "engineering_interpretation": (
            "Geometric efficiency of the blast pattern. Standard practice targets "
            "a ratio of approximately 0.8–1.2. Values below 0.8 (wide spacing) "
            "cause uneven energy distribution and backbreak. Values above 1.2 "
            "(tight spacing) cause excessive confinement and higher vibration."
        ),
        "mathematical_assumptions": [
            "Assumes single-row blasting or regular multi-row patterns.",
            "spacing_m clipped to >= 1e-6 to prevent division by zero.",
        ],
        "potential_limitations": [
            "Optimal ratio depends on rock type, explosive type, and excavation geometry.",
            "Does not capture the absolute scale of burden/spacing — a 0.5m/0.6m ratio "
            "and 1.5m/1.8m ratio give the same value but very different blast outcomes.",
        ],
        "references": ["IS 4081: Indian Standard for Blasting Practice"],
    },
    {
        "name": "charge_concentration",
        "formula": "max_charge_per_delay_kg / hole_depth_m",
        "input_columns": ["max_charge_per_delay_kg", "hole_depth_m"],
        "output_units": "kg/m (linear charge density)",
        "engineering_interpretation": (
            "Linear charge density — the explosive mass per unit hole length for "
            "the controlling delay. This parameter drives near-field vibration "
            "intensity. DGMS regulations for railway blasting apply limits partly "
            "based on this concept."
        ),
        "mathematical_assumptions": [
            "hole_depth_m clipped to >= 1e-6 to prevent division by zero.",
            "Assumes the controlling charge is loaded uniformly along the hole.",
            "Uses max_charge_per_delay (worst case), not average.",
        ],
        "potential_limitations": [
            "Actual coupling ratio (cartridge vs. hole diameter) affects energy transmission.",
            "Stemming length is not accounted for — effective loaded length may be less than hole depth.",
        ],
        "references": [
            "DGMS Technical Circular 7/1997 — Vibration limits for railway structures",
            "Dowding, Blast Vibration Monitoring and Control, 1985",
        ],
    },
    {
        "name": "rock_quality_index",
        "formula": "rock_ucs_mpa * rock_rqd_percent / 100",
        "input_columns": ["rock_ucs_mpa", "rock_rqd_percent"],
        "output_units": "MPa (scaled)",
        "engineering_interpretation": (
            "Combined rock mass strength indicator. Integrates intact rock strength "
            "(UCS) and fracturing degree (RQD). Low UCS combined with low RQD "
            "represents highly fractured weak rock — the most susceptible condition "
            "to blast-induced failure. The /100 term normalises RQD to [0, 1]."
        ),
        "mathematical_assumptions": [
            "Linear combination — does not capture non-linear interactions between UCS and RQD.",
            "RQD is treated as a continuous fraction, though it is defined as a percentage.",
        ],
        "potential_limitations": [
            "NOT equivalent to Bieniawski RMR (Rock Mass Rating) or GSI classification.",
            "RQD alone is a crude measure — does not capture joint orientation, roughness, or infill.",
            "UCS of intact rock may differ significantly from rock mass strength.",
            "Do not interpret as a validated geomechanical index.",
        ],
        "references": [
            "Bieniawski Z.T., Rock Mass Classifications, 1989 (RMR uses UCS and RQD but with more factors)",
        ],
    },
    {
        "name": "slope_stability_factor",
        "formula": "rock_rqd_percent / slope_angle_deg",
        "input_columns": ["rock_rqd_percent", "slope_angle_deg"],
        "output_units": "dimensionless",
        "engineering_interpretation": (
            "A simplified heuristic ratio of rock competence to slope steepness. "
            "Higher values suggest better rock quality relative to slope inclination. "
            "Values below approximately 1.0 suggest the slope angle may exceed "
            "what the rock quality can safely sustain."
        ),
        "mathematical_assumptions": [
            "slope_angle_deg clipped to >= 1e-6 to prevent division by zero.",
            "Linear relationship assumed — real stability depends on failure mode, water pressure, etc.",
            "Threshold of 1.0 is NOT a validated engineering design criterion.",
        ],
        "potential_limitations": [
            "CAUTION: This is NOT a formal factor of safety as defined in geomechanics.",
            "Real factor of safety requires limit equilibrium or numerical modelling.",
            "Ignores groundwater, joint orientation, blast vibration, and excavation geometry.",
            "Do not use this value to make real slope design decisions.",
        ],
        "references": [
            "Hoek E. & Bray J.W., Rock Slope Engineering, 1981 (reference for formal FS calculation)",
        ],
    },
    {
        "name": "blast_intensity",
        "formula": "max_charge_per_delay_kg * num_holes",
        "input_columns": ["max_charge_per_delay_kg", "num_holes"],
        "output_units": "kg (total charge on critical delay, estimated)",
        "engineering_interpretation": (
            "Proxy for the total explosive energy released in the most critical "
            "simultaneous detonation across all holes. High blast intensity in "
            "weak rock or near sensitive structures increases failure and vibration "
            "risk. Directly proportional to PPV per empirical attenuation laws."
        ),
        "mathematical_assumptions": [
            "Assumes all holes fire on a single delay — an overestimate for multi-delay rounds.",
            "Ignores variable charge distribution between holes.",
        ],
        "potential_limitations": [
            "Real PPV depends on scaled distance (D/sqrt(Q)), not absolute charge alone.",
            "Actual risk depends on distance to structure, which is not incorporated here.",
        ],
        "references": [
            "Siskind D.E. et al., USBM RI 8507 — Structure Response to Blasting, 1980",
        ],
    },
]
