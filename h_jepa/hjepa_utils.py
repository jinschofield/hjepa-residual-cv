import torch
from torch.nn import functional as F


def _loss_components(loss_cfg):
    components = {name: loss_cfg[name] for name in ("embed", "pixel", "proprio") if name in loss_cfg}
    return components or {"embed": loss_cfg}


def _loss_term_enabled(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return True
    if name not in component_cfg:
        return False
    return bool(component_cfg[name].get("enabled", False))


def _loss_term_weight(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return 1.0
    return float(component_cfg[name].get("weight", 1.0))


def _component_key(component, level):
    if component == "embed":
        return f"embed_{level}"
    return f"{component}_embed_{level}"


def _component_loss_key(loss_name, component, level_suffix):
    if component == "embed":
        return f"{loss_name}_loss{level_suffix}"
    return f"{loss_name}_loss_{component}{level_suffix}"


def _sigreg_module_name(component, level):
    if component == "embed":
        return f"sigreg_level{level}"
    return f"sigreg_{component}_level{level}"


def _pred_component(pred, output, level, component):
    # Fusion-level predictions are [pixel | proprio] along the channel dim (2 for patch
    # tokens, last otherwise).
    if component == "embed":
        return pred
    pixel_embed = output[f"pixel_embed_{level}"]
    dim = 2 if pixel_embed.ndim >= 5 else -1
    pixel_size = pixel_embed.size(dim)
    if component == "pixel":
        return pred.narrow(dim, 0, pixel_size)
    return pred.narrow(dim, pixel_size, pred.size(dim) - pixel_size)


def _gradlog(self, output, stage):
    """M1 (Nov 2): every N training steps (env HJEPA_GRADLOG=N, off by default) write the norm of the level-1 parameter gradient
    from the level-1 loss and from the level-2 loss, and their cosine, to $HJEPA_GRADLOG_FILE (jsonl)."""
    import os, json
    n = int(os.environ.get("HJEPA_GRADLOG", "0") or 0)
    if n <= 0 or "loss_level1" not in output or "loss_level2" not in output: return
    if not (torch.is_grad_enabled() and output["loss_level2"].requires_grad): return          # training steps only
    step = int(getattr(self, "global_step", 0))
    if step % n: return
    try: _gradlog_write(self, output, step)
    except Exception as e:                                                          # never let the diagnostic stop training
        print(f"gradlog skipped at step {step}: {e}", flush=True)


def _gradlog_write(self, output, step):
    import os, json
    ps = [p for p in self.model.get_level(1).parameters() if p.requires_grad]
    if not ps: return
    g1 = torch.autograd.grad(output["loss_level1"], ps, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(output["loss_level2"], ps, retain_graph=True, allow_unused=True)
    v1 = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten().float() for g, p in zip(g1, ps)])
    v2 = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten().float() for g, p in zip(g2, ps)])
    n1, n2 = v1.norm().item(), v2.norm().item(); cos = (v1 @ v2).item() / max(n1 * n2, 1e-12)
    rec = dict(step=step, norm_l1=n1, norm_l2=n2, cos=cos, loss_l1=float(output["loss_level1"]), loss_l2=float(output["loss_level2"]))
    with open(os.environ.get("HJEPA_GRADLOG_FILE", "gradlog.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")


def _fac(jepa, state, act_emb, eps, output, level_suffix):
    """Nov 2: factored prediction at a level with factored_on_embed (u = embedded action, length 1). eps = the predictor's output."""
    if not getattr(jepa, "factored_on_embed", False): return eps
    if output is not None: output[f"eps_pen{level_suffix}"] = (eps.float() ** 2).mean()
    one = torch.ones(state.shape[:2], device=state.device, dtype=state.dtype)
    return jepa.factored_combine(state, act_emb, one, eps)


def hjepa_forward(self, batch, stage, cfg, *, normalize_batch):
    """Encode HJEPA inputs, predict next states, and compute per-level losses."""
    normalize_batch(batch)

    output = self.model.encode_hierarchical(batch)

    total_loss = None
    for level in range(1, int(cfg.num_levels) + 1):
        level_suffix = f"_level{level}"
        level_cfg = cfg[f"level{level}"]
        history_size = int(level_cfg.wm.history_size)
        rollout_n = int(level_cfg.wm.get("rollout_n", 1))
        rollout_loss_weight = float(level_cfg.wm.get("rollout_loss_weight", 1.0))
        jepa = self.model.get_level(level)
        emb = output[f"embed_{level}"]
        act_emb = output[f"action_{level}"]

        nsteps = level_cfg.wm.get("nsteps", None)
        if nsteps is not None:
            pred_passes = jepa.parallel_unroll(emb, act_emb, int(nsteps))
            pred_emb = pred_passes.mean(dim=0)[:, 1:]
            tgt_emb = emb[:, 1:]
        elif rollout_n == 1:
            teacher_pred = _fac(jepa, emb[:, :history_size], act_emb[:, :history_size], jepa.predict(emb[:, :history_size], act_emb[:, :history_size]), output, level_suffix)
            pred_emb = teacher_pred
            tgt_emb = emb[:, 1 : history_size + 1]
        else:
            teacher_pred = _fac(jepa, emb[:, :history_size], act_emb[:, :history_size], jepa.predict(emb[:, :history_size], act_emb[:, :history_size]), output, level_suffix)
            rollout = emb[:, :history_size]
            for step in range(rollout_n):
                pred_step = jepa.predict(
                    rollout[:, -history_size:], act_emb[:, step : step + history_size]
                )[:, -1:]
                pred_step = _fac(jepa, rollout[:, -1:], act_emb[:, step + history_size - 1 : step + history_size], pred_step, None, level_suffix)
                rollout = torch.cat([rollout, pred_step], dim=1)
            pred_emb = rollout[:, history_size:]
            tgt_emb = emb[:, history_size : history_size + rollout_n]

        with torch.no_grad():
            output[f"mse_loss{level_suffix}"] = F.mse_loss(pred_emb, tgt_emb)
            output[f"l1_loss{level_suffix}"] = F.smooth_l1_loss(pred_emb, tgt_emb)
            output[f"dim_mean_loss{level_suffix}"] = tgt_emb.mean()
            output[f"dim_std_loss{level_suffix}"] = tgt_emb.std()
            output[f"dim_min_loss{level_suffix}"] = tgt_emb.min()
            output[f"dim_max_loss{level_suffix}"] = tgt_emb.max()

        level_loss = None
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            component_emb = output[_component_key(component, level)]
            component_loss = None
            tgt_component = (
                component_emb.detach() if level_cfg.wm.get("detach_pred_target") else component_emb
            )

            if _loss_term_enabled(component_cfg, "pred") and nsteps is not None:
                # Position 0 is the re-injected ground truth: score frames 1..T only, as teacher forcing.
                pred_component = _pred_component(pred_passes, output, level, component)[:, :, 1:]
                pred_loss = F.mse_loss(pred_component, tgt_component[:, 1:].unsqueeze(0).expand_as(pred_component))
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss
            elif _loss_term_enabled(component_cfg, "pred"):
                teacher_forcing_loss = F.mse_loss(
                    _pred_component(teacher_pred, output, level, component),
                    tgt_component[:, 1 : history_size + 1],
                )
                output[_component_loss_key("teacher_forcing", component, level_suffix)] = (
                    teacher_forcing_loss
                )
                if rollout_n == 1:
                    pred_loss = teacher_forcing_loss
                else:
                    rollout_loss = F.mse_loss(
                        _pred_component(pred_emb, output, level, component),
                        tgt_component[:, history_size : history_size + rollout_n],
                    )
                    output[_component_loss_key("rollout", component, level_suffix)] = rollout_loss
                    if history_size > 1:
                        pred_loss = teacher_forcing_loss + rollout_loss_weight * rollout_loss
                    else:
                        pred_loss = rollout_loss_weight * rollout_loss
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss

            if _loss_term_enabled(component_cfg, "sigreg"):
                sigreg = getattr(self, _sigreg_module_name(component, level))
                sigreg_loss = sigreg(component_emb.flatten(2).transpose(0, 1))
                output[_component_loss_key("sigreg", component, level_suffix)] = sigreg_loss
                weighted_sigreg_loss = _loss_term_weight(component_cfg, "sigreg") * sigreg_loss
                component_loss = (
                    weighted_sigreg_loss
                    if component_loss is None
                    else component_loss + weighted_sigreg_loss
                )

            if component_loss is None:
                continue
            output[f"{component}_loss{level_suffix}"] = component_loss
            level_loss = component_loss if level_loss is None else level_loss + component_loss

        action_sigreg_coeff = float(level_cfg.get("action_sigreg_coeff", 0.0))
        if action_sigreg_coeff > 0:
            action_sigreg_loss = getattr(self, _sigreg_module_name("action", level))(
                act_emb[:, : emb.size(1) - 1].transpose(0, 1)
            )
            output[_component_loss_key("sigreg", "action", level_suffix)] = action_sigreg_loss
            level_loss = level_loss + action_sigreg_coeff * action_sigreg_loss

        idm_coeff = float(level_cfg.get("idm_coeff", 0.0))
        if idm_coeff > 0:
            idm_loss = jepa.idm_loss_fn(emb, act_emb)
            output[f"idm_loss{level_suffix}"] = idm_loss
            level_loss = level_loss + idm_coeff * idm_loss

        ppe_weight = float(level_cfg.get("ppe_weight", 0.0))                            # Nov 15: predicted-performance-error head as an auxiliary loss (Meirhaeghe 2026)
        if ppe_weight > 0 and hasattr(jepa, "ppe_head") and nsteps is None:
            _H = history_size; _e = ((teacher_pred.float() - emb[:, 1 : _H + 1].float()) ** 2).sum(-1).detach()
            _p = jepa.ppe(emb[:, :_H], act_emb[:, :_H]).float(); _y = torch.log(_e + 1e-6)
            ppe_loss = F.smooth_l1_loss(_p, _y); output[f"ppe_loss{level_suffix}"] = ppe_loss
            with torch.no_grad(): output[f"ppe_corr{level_suffix}"] = torch.corrcoef(torch.stack([_p.reshape(-1), _y.reshape(-1)]))[0, 1]
            level_loss = ppe_loss * ppe_weight if level_loss is None else level_loss + ppe_weight * ppe_loss

        if f"dur_logits_{level}" in output:            # segmented level: duration head, cross-entropy over lengths d_min .. d_max
            logits = output[f"dur_logits_{level}"]; target = output[f"seg_len_{level}"] - int(jepa.seg_d_min)
            dur_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1).clamp(0, logits.shape[-1] - 1))
            output[f"dur_loss{level_suffix}"] = dur_loss
            w = float(level_cfg.get("segmentation", {}).get("dur_loss_weight", 0.1))
            level_loss = dur_loss * w if level_loss is None else level_loss + w * dur_loss

        if f"eps_pen{level_suffix}" in output and level_loss is not None:          # Nov 2: lambda * mean(eps^2) of the factored predictor
            level_loss = level_loss + jepa.factored_lambda * output[f"eps_pen{level_suffix}"]
        if level_loss is None:
            continue
        output[f"loss{level_suffix}"] = level_loss
        if level_loss.isnan():
            raise ValueError(f"NaN loss encountered at level {level}!")
        total_loss = level_loss if total_loss is None else total_loss + level_loss

    output["loss"] = total_loss
    _gradlog(self, output, stage)                                                    # M1 (Nov 2): HJEPA_GRADLOG=N logs level-1 gradients every N steps

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)

    return output


def create_world_model(cfg):
    from loss import InverseDynamicsLoss, InverseDynamicsModel, SIGReg
    from models.encoders.build_encoder import build_encoder
    from models.encoders.seq_encoder import SequenceEncoder, SequenceMLPEncoder
    from models.hjepa import HJEPA
    from models.jepa import FusionEncoder, JEPA, ProjectedEncoder, ProjectedPredictor
    from models.module import Embedder, build_projector
    from models.predictors.predictors import ARPredictor, CausalTransformerPredictor

    jepas = []
    embed_dims = {}
    pixel_embed_dims = {}
    proprio_embed_dims = {}

    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        target_length = int(level_cfg.wm.history_size) + int(level_cfg.wm.get("rollout_n", 1))
        encoder_cfg = dict(level_cfg.encoder)
        encoder_projector_cfg = encoder_cfg.pop("projector")

        if level_cfg.wm.get("use_proprio", False):
            pixel_spec = encoder_cfg.pop("pixel_encoder")
            proprio_spec = encoder_cfg.pop("proprio_encoder")

            pixel_base_encoder, hidden_dim = build_encoder(
                dict(pixel_spec["encoder"]),
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            pixel_output_dim = int(pixel_spec["projector"].get("output_dim", hidden_dim))
            pixel_encoder = ProjectedEncoder(
                pixel_base_encoder,
                build_projector(
                    pixel_spec["projector"],
                    input_dim=hidden_dim,
                    output_dim=pixel_output_dim,
                ),
            )

            proprio_encoder_cfg = dict(proprio_spec["encoder"])
            proprio_encoder_cfg.setdefault("input_dim", int(level_cfg.wm.proprio_dim))
            proprio_encoder_cfg.setdefault("output_dim", int(level_cfg.wm.proprio_emb_dim))
            proprio_base_encoder, proprio_hidden_dim = build_encoder(
                proprio_encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            proprio_output_dim = int(
                proprio_spec["projector"].get("output_dim", proprio_encoder_cfg["output_dim"])
            )
            proprio_encoder = ProjectedEncoder(
                proprio_base_encoder,
                build_projector(
                    proprio_spec["projector"],
                    input_dim=proprio_hidden_dim,
                    output_dim=proprio_output_dim,
                ),
            )

            hidden_dim = int(hidden_dim)
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            pixel_embed_dims[level] = pixel_output_dim
            proprio_embed_dims[level] = proprio_output_dim
            encoder = FusionEncoder(
                pixel_encoder=pixel_encoder,
                proprio_encoder=proprio_encoder,
                projector=build_projector(
                    encoder_projector_cfg,
                    input_dim=pixel_output_dim + proprio_output_dim,
                    output_dim=embed_dim,
                ),
                proprio_key="proprio" if level == 1 else "proprio_input",
            )
        else:
            base_encoder, hidden_dim = build_encoder(
                encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            encoder = ProjectedEncoder(
                base_encoder,
                build_projector(
                    encoder_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )
        embed_dims[level] = embed_dim

        predictor_cfg = dict(level_cfg.predictor)
        if predictor_cfg.pop("type", None) == "causal_transformer":
            predictor = CausalTransformerPredictor(input_dim=embed_dim, **predictor_cfg)
        else:
            predictor_projector_cfg = predictor_cfg.pop("projector")
            predictor = ProjectedPredictor(
                ARPredictor(
                    num_frames=level_cfg.wm.history_size,
                    input_dim=embed_dim,
                    output_dim=hidden_dim,
                    **predictor_cfg,
                ),
                build_projector(
                    predictor_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )

        action_encoder = None
        queue_size = 0
        if "action_encoder" in level_cfg:
            action_encoder_kwargs = dict(level_cfg.action_encoder)
            queue_size = int(action_encoder_kwargs.pop("queue_size", 0))
            if action_encoder_kwargs.pop("type", "sequence") == "mlp":
                action_encoder = SequenceMLPEncoder(
                    temporal_stride=int(level_cfg.get("stride", 1)), **action_encoder_kwargs
                )
            else:
                action_encoder = SequenceEncoder(**action_encoder_kwargs)

        action_embed_kwargs = dict(level_cfg.get("action_embed", {}))
        level1_segmented = level == 1 and "segmentation" in level_cfg
        if action_embed_kwargs.pop("type", None) == "identity":
            action_embed = torch.nn.Identity()
        else:
            if level == 1 and level1_segmented:
                # variable-length env-action blocks: pooled by the sequence encoder, then embedded like an upper level's macro-action
                action_embed_kwargs["input_dim"] = int(action_encoder.output_dim)
                action_embed_kwargs.setdefault("patch_embed", False)
            elif level == 1:
                action_embed_kwargs["input_dim"] = (
                    cfg.data.dataset.level1.frameskip * cfg.level1.wm.action_dim
                )
            action_embed_kwargs["emb_dim"] = embed_dim
            action_embed = Embedder(**action_embed_kwargs)

        jepa = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_embed=action_embed,
            action_encoder=action_encoder,
            level=level,
            action_queue_size=queue_size,
            temporal_stride=int(level_cfg.get("stride", 1)),
            temporal_window_size=int(level_cfg.get("window_size", 1)),
            target_length=target_length,
        )

        jepa.input_grad_scale = float(level_cfg.get("input_grad_scale", 1.0))   # M1 (Nov 2): 1 = default, 0 = stop-gradient into the level below
        if float(level_cfg.get("ppe_weight", 0.0)) > 0:                           # Nov 15: predicted-performance-error head trained with the level (override +levelN.ppe_weight=0.1 [+levelN.ppe_detach=true])
            _cd = int(action_encoder.output_dim) if isinstance(action_embed, torch.nn.Identity) else int(embed_dim)
            jepa.configure_ppe(int(embed_dim), _cd, detach=bool(level_cfg.get("ppe_detach", False)))
        fac = level_cfg.get("factored", None)                                      # Nov 2: factored predictor at any level of the joint trainer (level 1: u = embedded action, l = 1)
        if fac is not None:
            jepa.configure_factored(int(embed_dim), int(embed_dim), float(fac.get("lam", 0.0)))
            jepa.factored_mode = str(fac.get("mode", "full")); jepa.factored_on_embed = True
            if not hasattr(jepa, "seg_d_max"): jepa.seg_d_max = 1
        if "segmentation" in level_cfg:
            seg = level_cfg.segmentation
            cond_dim = int(action_encoder.output_dim) if (isinstance(action_embed, torch.nn.Identity) and action_encoder is not None) else int(embed_dim)
            jepa.configure_segmentation(int(seg.d_min), int(seg.d_max), embed_dim,
                                        env_action_dim=int(cfg.level1.wm.action_dim) if level == 1 else None, cond_dim=cond_dim)

        if float(level_cfg.get("idm_coeff", 0.0)) > 0:
            jepa.idm_loss_fn = InverseDynamicsLoss(
                InverseDynamicsModel(
                    state_dim=embed_dim,
                    hidden_dim=int(level_cfg.idm.hidden_dim),
                    action_dim=int(level_cfg.idm.get("action_dim", 0) or level_cfg.predictor.action_dim),   # Nov 25: configs without predictor.action_dim pass the macro-action latent width through idm.action_dim
                )
            )

        jepas.append(jepa)

    world_model = HJEPA(jepas=jepas)
    world_model.embed_dims = embed_dims
    world_model.pixel_embed_dims = pixel_embed_dims
    world_model.proprio_embed_dims = proprio_embed_dims

    losses = {}
    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            if not _loss_term_enabled(component_cfg, "sigreg"):
                continue
            sigreg_cfg = component_cfg.sigreg
            sigreg_kwargs = {
                k: v for k, v in sigreg_cfg.items() if k not in {"enabled", "weight"}
            }
            losses[_sigreg_module_name(component, level)] = SIGReg(**sigreg_kwargs)
        if float(level_cfg.get("action_sigreg_coeff", 0.0)) > 0:
            losses[_sigreg_module_name("action", level)] = SIGReg()

    return world_model, losses
