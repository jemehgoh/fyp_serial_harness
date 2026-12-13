"""Conversion between the wire structs (wire.py) and the protobuf messages
(proto/harness.proto), the host's in-memory and on-disk format."""
from __future__ import annotations

from . import wire
from .pb import harness_pb2 as pb


def hello_to_pb(h: wire.Hello) -> pb.Hello:
    return pb.Hello(
        fw_git_sha=h.fw_git_sha, model_crc=h.model_crc,
        build_flags=h.build_flags, cpu_hz=h.cpu_hz, npu_hz=h.npu_hz,
        in_width=h.in_width, in_height=h.in_height,
        in_channels=h.in_channels, in_format=h.in_format, max_det=h.max_det,
        in_scale=h.in_scale, in_zero_point=h.in_zero_point,
        prof_overhead=h.prof_overhead, n_features=h.n_features,
        n_regions=h.n_regions)


def config_to_pb(c: wire.Config) -> pb.Config:
    return pb.Config(
        score_floor_eval=c.score_floor_eval,
        score_floor_deploy=c.score_floor_deploy, nms_iou=c.nms_iou,
        max_det=c.max_det, profile=bool(c.flags & wire.CFG_FLAG_PROFILE),
        return_features=bool(c.flags & wire.CFG_FLAG_FEATURES),
        run_discriminator=bool(c.flags & wire.CFG_FLAG_DISC),
        rx_timeout_ms=c.rx_timeout_ms)


def config_from_pb(m: pb.Config) -> wire.Config:
    """For resuming: resend the recorded CONFIG."""
    return wire.Config.make(m.score_floor_eval, m.score_floor_deploy,
                            m.nms_iou, m.max_det, profile=m.profile,
                            features=m.return_features,
                            disc=m.run_discriminator,
                            rx_timeout_ms=m.rx_timeout_ms)


def timing_to_pb(t: wire.Timing) -> pb.Timing:
    return pb.Timing(
        cpu_hz=t.cpu_hz, npu_hz=t.npu_hz, cyc_npu=t.cyc[0], cyc_nms=t.cyc[1],
        cyc_feat=t.cyc[2], cyc_disc=t.cyc[3], cyc_crop=t.cyc[4],
        tim_npu=t.tim_npu, tim_hz=t.tim_hz, irq_npu=t.irq_npu,
        valid_mask=t.valid)


def timing_from_pb(m: pb.Timing) -> wire.Timing:
    return wire.Timing(m.cpu_hz, m.npu_hz,
                       (m.cyc_npu, m.cyc_nms, m.cyc_feat, m.cyc_disc, m.cyc_crop),
                       m.tim_npu, m.tim_hz, m.irq_npu, m.valid_mask)


def result_to_pb(r: wire.Result) -> pb.Result:
    return pb.Result(
        image_id=r.hdr.image_id, det_truncated=r.truncated,
        dets=[pb.Detection(x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                           score=d.score, cls=d.cls) for d in r.dets],
        features=list(r.features), disc_valid=r.disc_valid,
        disc_score=r.hdr.disc_score, timing=timing_to_pb(r.timing),
        deploy_differs=r.deploy_differs)
