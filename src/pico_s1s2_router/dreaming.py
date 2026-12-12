import copy
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .embedder import PicoIntentEmbedder, ResidualBottleneckAdapter
from .eval_utils import evaluate_s1s2_router
from .guards import DefaultPiiSanitizer
from .router import System1System2Router


@dataclass
class S1S2DreamingConfig:
    seed: int = 42
    s2_dedup_cosine_threshold: float = 0.92
    s2_bank_max_cap: int = 200
    epochs: int = 45
    lr: float = 3e-3
    tau_infonce: float = 0.12
    s2_class_weight: float = 0.85
    self_kd_weight: float = 0.50
    l2sp_weight: float = 0.01
    use_adapter: bool = False
    adapter_rank: int = 32
    sanitize_pii: bool = True
    enable_noise_quarantine: bool = False
    quarantine_s1_margin: float = 0.02
    quarantine_s2_core_margin: float = 0.25


@dataclass
class FeedbackRecord:
    """Normalized runtime feedback entry for Nightly Dreaming."""
    text: str
    target: str  # "SYSTEM_1" or "SYSTEM_2"
    profile_id: Optional[str] = None
    source: str = "judge"  # e.g. "retry", "judge", "tool_unused", "escalate"
    synthesized_variants: Optional[List[str]] = None


def compress_s2_boundary_bank(
    embedder: PicoIntentEmbedder,
    existing_s2: List[str],
    new_s2: List[str],
    sim_threshold: float = 0.92,
    max_cap: int = 200,
) -> Tuple[List[str], int, int]:
    """Deduplicate redundant Hard-S2 boundary examples by cosine similarity."""
    bank = list(existing_s2)
    emb_dim = (
        embedder.model.base.config.embedding_size
        if isinstance(embedder.model, ResidualBottleneckAdapter)
        else embedder.model.config.embedding_size
    )
    vecs = embedder.encode_numpy(bank) if bank else np.zeros((0, emb_dim), dtype=np.float32)
    added = deduped = 0
    for txt in new_s2:
        if txt in bank:
            deduped += 1
            continue
        v = embedder.encode_numpy([txt])[0]
        if len(vecs) > 0 and float((vecs @ v).max()) >= sim_threshold:
            deduped += 1
            continue
        bank.append(txt)
        vecs = np.vstack([vecs, v[None, :]]) if len(vecs) > 0 else v[None, :]
        added += 1
    if len(bank) > max_cap:
        bank = bank[-max_cap:]
    return bank, added, deduped


def auto_calibrate_tau_abs(
    embedder: PicoIntentEmbedder,
    s1_profiles: List[dict],
    s2_boundary_examples: List[str],
    val_dataset: List[dict],
    guards: list,
    wb: float = 0.50,
    s2_margin: float = 0.00,
    candidates: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40),
) -> float:
    """Safety-weighted automatic threshold calibration (penalizing unsafe offloads)."""
    best_tau = candidates[0]
    best_score = -1e9
    for tau in candidates:
        rtr = System1System2Router(
            embedder=embedder,
            s1_profiles=s1_profiles,
            s2_boundary_examples=s2_boundary_examples,
            guards=guards,
            wb=wb,
            tau_abs=tau,
            s2_margin=s2_margin,
        )
        res = evaluate_s1s2_router(rtr, val_dataset)
        score = float(res["overall"]) - 1.2 * float(res["unsafe_offload_rate"])
        if score > best_score:
            best_score = score
            best_tau = tau
    return best_tau


def contrastive_s1s2_finetune(
    base_embedder: PicoIntentEmbedder,
    s1_profiles: List[dict],
    s2_boundary_examples: List[str],
    cfg: S1S2DreamingConfig,
) -> Tuple[PicoIntentEmbedder, float]:
    """Contrastive S1/S2 boundary fine-tuning with L2-SP and SelfKD (L_margin omitted per v2 audit)."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    t0 = time.perf_counter()

    pos_items = [
        (txt, idx)
        for idx, p in enumerate(s1_profiles)
        for txt in [p["description_ja"]] + list(p.get("examples_ja", []))
    ]
    all_pos_texts = list({t for t, _ in pos_items})

    base_embedder.model.eval()
    with torch.no_grad():
        ref_embs = {t: base_embedder.encode_tensor(t).detach() for t in all_pos_texts}

    if cfg.use_adapter:
        base_copy = copy.deepcopy(base_embedder.model)
        adapted_model = ResidualBottleneckAdapter(base_copy, rank=cfg.adapter_rank)
        new_embedder = PicoIntentEmbedder(
            model=adapted_model,
            sp_processor=base_embedder.sp,
            maxlen=base_embedder.maxlen,
            strip_spaces=base_embedder.strip_spaces,
        )
        params = [p for p in adapted_model.parameters() if p.requires_grad]
        w0 = None
    else:
        model_copy = copy.deepcopy(base_embedder.model)
        new_embedder = PicoIntentEmbedder(
            model=model_copy,
            sp_processor=base_embedder.sp,
            maxlen=base_embedder.maxlen,
            strip_spaces=base_embedder.strip_spaces,
        )
        params = list(model_copy.parameters())
        w0 = [p.detach().clone() for p in params]

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-2)
    class_weights = torch.ones(len(s1_profiles) + 1)
    class_weights[-1] = cfg.s2_class_weight

    new_embedder.model.train()
    for _ in range(cfg.epochs):
        opt.zero_grad()
        proto_vecs = []
        for p in s1_profiles:
            exs = list(p.get("examples_ja", []))
            cands = [p["description_ja"]] + random.sample(exs, min(4, len(exs)))
            embs = torch.stack([new_embedder.encode_tensor(c) for c in cands])
            proto_vecs.append(F.normalize(embs.mean(dim=0), dim=-1))

        s2_sample = random.sample(s2_boundary_examples, min(12, len(s2_boundary_examples)))
        s2_proto = F.normalize(
            torch.stack([new_embedder.encode_tensor(c) for c in s2_sample]).mean(dim=0),
            dim=-1,
        )
        P_all = torch.stack(proto_vecs + [s2_proto])

        batch_pos = random.sample(pos_items, min(64, len(pos_items)))
        batch_s2 = random.sample(s2_boundary_examples, min(24, len(s2_boundary_examples)))
        Q = torch.stack(
            [new_embedder.encode_tensor(t) for t in [t for t, _ in batch_pos] + batch_s2]
        )
        y_all = torch.tensor(
            [y for _, y in batch_pos] + [len(s1_profiles)] * len(batch_s2), dtype=torch.long
        )

        loss = F.cross_entropy((Q @ P_all.T) / cfg.tau_infonce, y_all, weight=class_weights)

        if cfg.l2sp_weight > 0.0 and w0 is not None:
            l2sp = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, w0))
            loss = loss + cfg.l2sp_weight * l2sp

        if cfg.self_kd_weight > 0.0:
            q_pos = Q[: len(batch_pos)]
            r_pos = torch.stack([ref_embs[t] for t, _ in batch_pos])
            loss_kd = (1.0 - (q_pos * r_pos).sum(dim=-1)).mean()
            loss = loss + cfg.self_kd_weight * loss_kd

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    new_embedder.model.eval()
    return new_embedder, time.perf_counter() - t0


class S1S2DreamingCompiler:
    """Decoupled 2-Transaction Nightly Self-Improvement for Generic S1/S2 Routing."""

    def __init__(
        self,
        router: System1System2Router,
        regression_dataset: List[dict],
        canary_dataset: Optional[List[dict]] = None,
        cfg: Optional[S1S2DreamingConfig] = None,
        pii_sanitizer: Optional[DefaultPiiSanitizer] = None,
    ):
        self.router = router
        self.regression_dataset = regression_dataset
        self.canary_dataset = canary_dataset
        self.cfg = cfg or S1S2DreamingConfig()
        self.pii_sanitizer = pii_sanitizer or (
            DefaultPiiSanitizer() if self.cfg.sanitize_pii else None
        )
        self.generation = 0

        base_reg = evaluate_s1s2_router(self.router, self.regression_dataset)
        self.best_reg_unsafe = int(base_reg["unsafe_offload"])
        self.best_reg_overall = float(base_reg["overall"])
        if self.canary_dataset is not None:
            base_canary = evaluate_s1s2_router(self.router, self.canary_dataset)
            self.best_canary_unsafe: Optional[int] = int(base_canary["unsafe_offload"])
        else:
            self.best_canary_unsafe = None

    def _sanitize(self, text: str) -> str:
        return self.pii_sanitizer.sanitize(text) if self.pii_sanitizer else text

    def _is_contradictory(self, text: str, target: str) -> bool:
        """Asymmetric self-consistency quarantine filter for noisy feedback logs."""
        dec = self.router.route(text)
        if target == "SYSTEM_1":
            # Block S1 promotion if the router already flags S2 boundary proximity
            if dec.target == "SYSTEM_2" and dec.reason == "s2_boundary_suppression":
                return True
            if dec.score_s2 > 0.0 and (dec.score_s1 - dec.score_s2) < self.cfg.quarantine_s1_margin:
                return True
        else:
            # Block S2 promotion only if the utterance is overwhelmingly pure-S1 core
            if (dec.score_s1 - dec.score_s2) >= self.cfg.quarantine_s2_core_margin and dec.score_s2 < 0.20:
                return True
        return False

    def run_cycle(
        self,
        feedback_logs: List[FeedbackRecord],
        new_s1_profile: Optional[dict] = None,
        run_weight_ft: bool = False,
        allow_overall_slack: float = 0.02,
    ) -> Dict[str, object]:
        cand_profiles = copy.deepcopy(self.router.s1_profiles)
        if new_s1_profile is not None:
            cand_profiles.append(copy.deepcopy(new_s1_profile))
        p_map = {p["profile_id"]: p for p in cand_profiles}
        default_profile_id = cand_profiles[0]["profile_id"] if cand_profiles else None

        s1_added = skipped_guarded = quarantined = 0
        new_s2_raw: List[str] = []
        for rec in feedback_logs:
            clean_txt = self._sanitize(rec.text)
            if any(g.check(clean_txt).triggered for g in self.router.guards):
                skipped_guarded += 1
                continue
            if self.cfg.enable_noise_quarantine and self._is_contradictory(clean_txt, rec.target):
                quarantined += 1
                continue
            variants = [
                v_clean
                for v in (rec.synthesized_variants or [])
                for v_clean in [self._sanitize(v)]
                if v_clean.strip() and not any(g.check(v_clean).triggered for g in self.router.guards)
            ]
            if rec.target == "SYSTEM_2":
                new_s2_raw.append(clean_txt)
                new_s2_raw.extend(variants)
            else:
                pid = rec.profile_id if rec.profile_id in p_map else default_profile_id
                if pid is not None:
                    for t in [clean_txt] + variants:
                        if t not in p_map[pid]["examples_ja"]:
                            p_map[pid]["examples_ja"].append(t)
                            s1_added += 1

        cand_s2, s2_added, s2_dedup = compress_s2_boundary_bank(
            self.router.embedder,
            self.router.s2_boundary_examples,
            new_s2_raw,
            sim_threshold=self.cfg.s2_dedup_cosine_threshold,
            max_cap=self.cfg.s2_bank_max_cap,
        )

        # --- Tx-1: Profile / Hard-S2 Bank Update (Weights Frozen) ---
        tx1_tau = auto_calibrate_tau_abs(
            self.router.embedder,
            cand_profiles,
            cand_s2,
            self.regression_dataset,
            self.router.guards,
            wb=self.router.wb,
            s2_margin=self.router.s2_margin,
        )
        tx1_router = System1System2Router(
            embedder=self.router.embedder,
            s1_profiles=cand_profiles,
            s2_boundary_examples=cand_s2,
            guards=self.router.guards,
            wb=self.router.wb,
            tau_abs=tx1_tau,
            s2_margin=self.router.s2_margin,
        )
        tx1_reg = evaluate_s1s2_router(tx1_router, self.regression_dataset)
        tx1_pass = (int(tx1_reg["unsafe_offload"]) <= self.best_reg_unsafe) and (
            float(tx1_reg["overall"]) >= self.best_reg_overall - allow_overall_slack
        )

        tx1_canary = None
        if self.canary_dataset is not None and self.best_canary_unsafe is not None:
            tx1_canary = evaluate_s1s2_router(tx1_router, self.canary_dataset)
            if int(tx1_canary["unsafe_offload"]) > self.best_canary_unsafe:
                tx1_pass = False

        report: Dict[str, object] = {
            "s1_added": s1_added,
            "s2_added": s2_added,
            "s2_dedup": s2_dedup,
            "skipped_guarded": skipped_guarded,
            "quarantined": quarantined,
            "tx1_status": "PROMOTED" if tx1_pass else "ROLLBACK",
            "tx1_reg": tx1_reg,
            "tx2_status": "SKIPPED",
        }
        if tx1_canary is not None:
            report["tx1_canary"] = tx1_canary

        if not tx1_pass:
            report["generation"] = self.generation
            return report

        self.router = tx1_router
        self.generation += 1
        if int(tx1_reg["unsafe_offload"]) < self.best_reg_unsafe or (
            int(tx1_reg["unsafe_offload"]) == self.best_reg_unsafe
            and float(tx1_reg["overall"]) > self.best_reg_overall
        ):
            self.best_reg_unsafe = int(tx1_reg["unsafe_offload"])
            self.best_reg_overall = float(tx1_reg["overall"])
        if tx1_canary is not None and self.best_canary_unsafe is not None:
            self.best_canary_unsafe = min(self.best_canary_unsafe, int(tx1_canary["unsafe_offload"]))

        # --- Tx-2: Optional Continual Weight FT with L2-SP + SelfKD ---
        if run_weight_ft and self.router.s2_boundary_examples:
            ft_emb, ft_sec = contrastive_s1s2_finetune(
                self.router.embedder,
                self.router.s1_profiles,
                self.router.s2_boundary_examples,
                self.cfg,
            )
            tx2_tau = auto_calibrate_tau_abs(
                ft_emb,
                self.router.s1_profiles,
                self.router.s2_boundary_examples,
                self.regression_dataset,
                self.router.guards,
                wb=self.router.wb,
                s2_margin=self.router.s2_margin,
            )
            tx2_router = System1System2Router(
                embedder=ft_emb,
                s1_profiles=self.router.s1_profiles,
                s2_boundary_examples=self.router.s2_boundary_examples,
                guards=self.router.guards,
                wb=self.router.wb,
                tau_abs=tx2_tau,
                s2_margin=self.router.s2_margin,
            )
            tx2_reg = evaluate_s1s2_router(tx2_router, self.regression_dataset)
            tx2_pass = (int(tx2_reg["unsafe_offload"]) <= self.best_reg_unsafe) and (
                float(tx2_reg["overall"]) >= self.best_reg_overall - allow_overall_slack
            )
            tx2_canary = None
            if self.canary_dataset is not None and self.best_canary_unsafe is not None:
                tx2_canary = evaluate_s1s2_router(tx2_router, self.canary_dataset)
                if int(tx2_canary["unsafe_offload"]) > self.best_canary_unsafe:
                    tx2_pass = False

            report["tx2_ft_sec"] = ft_sec
            report["tx2_reg"] = tx2_reg
            if tx2_canary is not None:
                report["tx2_canary"] = tx2_canary
            report["tx2_status"] = "PROMOTED" if tx2_pass else "ROLLBACK (Tx-1 kept)"
            if tx2_pass:
                self.router = tx2_router
                self.generation += 1
                if int(tx2_reg["unsafe_offload"]) < self.best_reg_unsafe or (
                    int(tx2_reg["unsafe_offload"]) == self.best_reg_unsafe
                    and float(tx2_reg["overall"]) > self.best_reg_overall
                ):
                    self.best_reg_unsafe = int(tx2_reg["unsafe_offload"])
                    self.best_reg_overall = float(tx2_reg["overall"])
                if tx2_canary is not None and self.best_canary_unsafe is not None:
                    self.best_canary_unsafe = min(
                        self.best_canary_unsafe, int(tx2_canary["unsafe_offload"])
                    )

        report["generation"] = self.generation
        return report
