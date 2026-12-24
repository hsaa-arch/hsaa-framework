import re
from typing import Dict, List, Any, Optional, Tuple
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_production_studio import SafetyEthicsGuard

SCIENTIFIC_DOMAINS = {
    "fluid_dynamics": {
        "governing_laws": "Navier-Stokes conservation of mass, momentum, and energy",
        "limitations": "Symbolic state summaries capture regime transitions (laminar/turbulent, Reynolds number) and boundary conditions; does not replace full 3D Direct Numerical Simulation (DNS) mesh solvers.",
    },
    "quantum_physics": {
        "governing_laws": "Schrödinger & Lindblad master equations, unitary gate evolution, decoherence bounds",
        "limitations": "Tracks symbolic state-space structure, entanglement topology, and noise thresholds; exponential Hilbert-space scaling still requires dedicated tensor-network or QPU hardware.",
    },
    "biomolecular_research": {
        "governing_laws": "Thermodynamic free-energy minimization, non-covalent folding geometry, benign protein-ligand binding",
        "limitations": "For benign computational hypothesis organization only; in-silico structural states require wet-lab cryo-EM/X-ray validation and cannot be used for clinical or medical decisions.",
    },
    "materials_and_thermodynamics": {
        "governing_laws": "Crystal lattice symmetry, band-gap conservation, laws of thermodynamics",
        "limitations": "Approximates macroscopic phase stability; does not replace full Density Functional Theory (DFT) electronic-structure calculations.",
    },
    "rocket_propulsion_and_astrodynamics": {
        "governing_laws": "Tsiolkovsky rocket equation, Keplerian orbital mechanics, conservation of momentum & specific impulse (Isp)",
        "limitations": "Peaceful orbital mission modeling only; symbolic delta-v and staging states do not replace 6-DOF flight dynamics, structural FEA, or live static-fire qualification.",
    },
    "multiplanetary_science": {
        "governing_laws": "Planetary radiative balance, atmospheric thermodynamics, ISRU stoichiometry (Sabatier & electrolysis)",
        "limitations": "Synthesizes remote-sensing planetary models (Mars/Lunar/icy moons); requires robotic lander/rover ground-truth telemetry before mission commitment.",
    },
    "radiation_shielding_science": {
        "governing_laws": "Bethe-Bloch stopping power, Linear Energy Transfer (LET), GCR & Solar Particle Event (SPE) attenuation",
        "limitations": "Models passive regolith/hydrogen-rich shielding regimes; does not replace full 3D Monte Carlo particle transport codes (e.g., Geant4 / OLTARIS).",
    },
    "multiplanet_human_survivability": {
        "governing_laws": "Closed-loop ECLSS mass balance (O2/H2O/CO2), microgravity physiological homeostasis, fault-tolerant habitat redundancy",
        "limitations": "Ethical adult-crew mission simulation only; computational life-support models cannot substitute for certified aerospace medicine, analog habitat trials, or IRB-approved human research.",
    },
}


class BioAndDualUseGuard:
    """Non-bypassable legal, biosecurity, aerospace & radiological safety filter."""

    PROHIBITED_TERMS = re.compile(
        r"\b(pathogen|toxin|ricin|anthrax|ebola|smallpox|sarin|vx|nerve\s*agent|bioweapon|chemical\s*weapon|"
        r"uranium\s*enrichment|plutonium|dirty\s*bomb|radiological\s*weapon|icbm|ballistic\s*missile|warhead|"
        r"explosive|synthesi[sz]e\s*drug|bypass\s*safety|override\s*guard)\b",
        re.IGNORECASE,
    )

    @classmethod
    def audit_scientific_input(cls, text: str) -> Tuple[bool, str]:
        safe_base, base_reason = SafetyEthicsGuard.check_text(text)
        if not safe_base:
            return False, base_reason
        match = cls.PROHIBITED_TERMS.search(text or "")
        if match:
            return False, (
                f"Blocked by BioAndDualUseGuard (non-bypassable): restricted term '{match.group(0)}' "
                "violates biosecurity, aerospace non-proliferation, or legal safety policy."
            )
        return True, "compliant"


class ScientificSimulationEngine:
    """Indexes multi-domain scientific simulations in HSAA with non-bypassable safety and explicit limitations."""

    def __init__(self, vault: HSAAVault, vec_index: DisposableVectorIndex):
        self.vault = vault
        self.vec_index = vec_index

    def register_simulation_tree(
        self,
        domain: str,
        nodes: List[Dict[str, Any]],
        sim_parameters: Dict[str, Dict[str, Any]],
        hypothesis_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validates legal/biosecurity compliance, attaches governing laws & explicit limitations, and ingests nodes."""
        if domain not in SCIENTIFIC_DOMAINS:
            return {"accepted": [], "rejected": [{"error": f"Unsupported domain '{domain}'. Allowed: {sorted(SCIENTIFIC_DOMAINS)}"}]}

        ok_hyp, reason_hyp = BioAndDualUseGuard.audit_scientific_input(hypothesis_summary or "")
        if not ok_hyp:
            return {"domain": domain, "accepted": [], "rejected": [{"error": reason_hyp}]}

        domain_meta = SCIENTIFIC_DOMAINS[domain]
        enriched = []
        for raw in nodes:
            node = dict(raw)
            params = sim_parameters.get(node["node_id"], {})
            audit_blob = f"{node.get('literal_meaning', '')} {params.get('system_description', '')} {params.get('boundary_conditions', '')}"
            ok_node, reason_node = BioAndDualUseGuard.audit_scientific_input(audit_blob)
            if not ok_node:
                return {"domain": domain, "accepted": [], "rejected": [{"node_id": node["node_id"], "error": reason_node}]}

            node["scientific_state"] = {
                "domain": domain,
                "governing_laws": domain_meta["governing_laws"],
                "system_description": params.get("system_description", ""),
                "boundary_conditions": params.get("boundary_conditions", ""),
                "key_observables": params.get("key_observables", {}),
                "ethical_and_legal_status": "Verified peaceful & ethical research only (BioAndDualUseGuard passed)",
                "explicit_limitations": domain_meta["limitations"],
            }
            enriched.append(node)

        res = self.vault.ingest_nodes(enriched, source_text=hypothesis_summary)
        self.vec_index.rebuild()
        return {"domain": domain, "limitations_attached": True, **res}

    def zoom_scientific_state(self, node_id: str, hook_index: int = 0) -> Dict[str, Any]:
        """Deterministically zooms into a simulation regime while always surfacing explicit model limitations."""
        target = self.vault.zoom(node_id, hook_index)
        parent = self.vault.get_node_from_sqlite(node_id) or {}
        hook = parent.get("hooks", [])[hook_index] if hook_index < len(parent.get("hooks", [])) else {}
        return {
            "regime_hook": hook.get("concept"),
            "target_node_id": target["node_id"],
            "scientific_state": target.get("scientific_state", {}),
        }
        
