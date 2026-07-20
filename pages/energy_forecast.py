from __future__ import annotations

import html
import io
import time
from datetime import date, datetime, time as datetime_time
from typing import Any

import pandas as pd
import streamlit as st

from charts.forecast_charts import (
    render_bus_risk,
    render_city_demand_map,
    render_long_term_forecast,
    render_region_growth,
    render_short_term_forecast,
)
from components.metric_card import metric_grid
from components.panel import render_section_header, render_section_note
from components.status_badge import render_alert_list, render_status_list
from services.forecast_client import (
    ForecastServiceError,
    get_forecast_job,
    get_service_health,
    get_service_metadata,
    submit_forecast_job,
)


LONG_HORIZONS = [30, 60, 90]
SHORT_HORIZONS = [30, 60, 120]


def _jump_button(label: str, page_key: str, key: str, handoff: dict[str, Any]) -> None:
    if st.button(label, key=key, use_container_width=True):
        st.session_state["forecast_handoff"] = handoff
        st.session_state["active_page"] = page_key
        st.rerun()


def _render_action_card(title: str, text: str, target: str, button_label: str, key: str, handoff: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="forecast-action-card">
            <div class="forecast-action-title">{html.escape(title)}</div>
            <div class="forecast-action-text">{html.escape(text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _jump_button(button_label, target, key, handoff)


def _format_region_table(region_summary: pd.DataFrame) -> pd.DataFrame:
    table = region_summary[["region_label", "bus_count", "horizon_load_mw", "growth_pct", "priority"]].copy()
    table = table.rename(columns={
        "region_label": "片区",
        "bus_count": "节点数",
        "horizon_load_mw": "预测日均负荷(MW)",
        "growth_pct": "变化率(%)",
        "priority": "规划状态",
    })
    table["预测日均负荷(MW)"] = table["预测日均负荷(MW)"].round(1)
    table["变化率(%)"] = table["变化率(%)"].round(1)
    return table


def _service_context() -> tuple[dict[str, Any], dict[str, Any] | None]:
    try:
        health = get_service_health()
        metadata = get_service_metadata() if health.get("status") == "healthy" else None
        return health, metadata
    except ForecastServiceError as exc:
        return {"status": "offline", "error": str(exc)}, None


def _parse_uploaded_data(content: bytes, bus_columns: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    frame.columns = [str(column).replace("\ufeff", "").strip() for column in frame.columns]
    if "Time" not in frame:
        raise ValueError("上传文件缺少 Time 字段")
    missing = [column for column in bus_columns if column not in frame]
    if missing:
        raise ValueError(f"上传文件缺少 {len(missing)} 个 Bus 字段")

    frame["Time"] = pd.to_datetime(frame["Time"], errors="coerce")
    frame = frame.dropna(subset=["Time"]).sort_values("Time")
    frame[bus_columns] = frame[bus_columns].apply(pd.to_numeric, errors="coerce")
    if len(frame) < 96:
        raise ValueError("上传文件至少需要 96 条连续的 15 分钟数据")
    window = frame[["Time", *bus_columns]].tail(96).copy()
    if window[bus_columns].isna().any().any() or (window[bus_columns] < 0).any().any():
        raise ValueError("最新 96 条数据包含缺失值或负负荷")
    intervals = window["Time"].diff().dropna().dt.total_seconds() / 60
    if not intervals.eq(15).all():
        raise ValueError("最新 96 条数据不是连续的 15 分钟序列")
    summary = {
        "rows": len(window),
        "nodes": len(bus_columns),
        "start": window["Time"].iloc[0],
        "end": window["Time"].iloc[-1],
    }
    return window, summary


def _run_job(payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        with st.status("Tri_Mamba 预测任务", expanded=True) as status:
            run_id = submit_forecast_job(payload)
            progress_bar = st.progress(0, text="任务已提交")
            message_slot = st.empty()
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                job = get_forecast_job(run_id)
                progress = int(job.get("progress", 0))
                message = str(job.get("message", "正在运行"))
                progress_bar.progress(max(0, min(progress, 100)), text=message)
                message_slot.caption(f"RUN ID · {run_id}")
                if job["status"] == "completed":
                    status.update(label="Tri_Mamba 预测完成", state="complete", expanded=False)
                    return job["result"]
                if job["status"] == "failed":
                    status.update(label="Tri_Mamba 预测失败", state="error", expanded=True)
                    st.error(message)
                    return None
                time.sleep(0.4)
            status.update(label="Tri_Mamba 预测超时", state="error", expanded=True)
            st.error("预测任务超过 5 分钟，已停止页面等待。")
    except ForecastServiceError as exc:
        st.error(f"推理服务调用失败：{exc}")
    return None


def _render_run_receipt(result: dict[str, Any]) -> None:
    validation = result["short"]["metrics"].get("validation")
    validation_text = f"{validation['wmape']:.2f}%" if validation else "待回传"
    rows = [
        ("运行编号", result["run_id"]),
        ("模型版本", result["model_version"]),
        ("预测设备", result["device"]),
        ("输入窗口", f"{result['input_start'][5:16]} 至 {result['input_end'][5:16]}"),
        ("运行耗时", f"{result['duration_sec']:.2f} 秒"),
        ("回放 WMAPE", validation_text),
    ]
    content = "".join(
        f"<div><span>{html.escape(label)}</span><b>{html.escape(str(value))}</b></div>"
        for label, value in rows
    )
    st.markdown(f"<div class='forecast-run-receipt'>{content}</div>", unsafe_allow_html=True)


def _render_empty_state(health: dict[str, Any]) -> None:
    state = "推理服务就绪" if health.get("status") == "healthy" else "推理服务未连接"
    tone = "ready" if health.get("status") == "healthy" else "offline"
    st.markdown(
        f"""
        <div class="forecast-empty-state forecast-empty-{tone}">
            <div class="forecast-empty-kicker">TRI_MAMBA · ONLINE INFERENCE</div>
            <div class="forecast-empty-title">等待预测任务</div>
            <div class="forecast-empty-status">{state}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render() -> None:
    health, metadata = _service_context()
    service_ready = health.get("status") == "healthy" and metadata is not None
    left, center, right = st.columns([1.15, 2.6, 1.15], gap="large")

    with left:
        with st.container(border=True):
            render_section_header("预测配置", "TRI_MAMBA")
            input_mode = st.radio(
                "数据输入",
                options=["historical", "upload"],
                format_func=lambda value: "历史回放" if value == "historical" else "上传数据",
                horizontal=True,
                key="forecast_input_mode",
            )

            origin = None
            uploaded_window = None
            upload_summary = None
            upload_error = None
            if input_mode == "historical":
                default_date = date(2023, 12, 1)
                selected_date = st.date_input(
                    "预测起点日期",
                    value=default_date,
                    min_value=date(2023, 6, 2),
                    max_value=date(2023, 12, 31),
                    key="forecast_origin_date",
                )
                selected_time = st.time_input(
                    "预测起点时间",
                    value=datetime_time(0, 0),
                    step=900,
                    key="forecast_origin_time",
                )
                origin = datetime.combine(selected_date, selected_time).isoformat()
            else:
                uploaded_file = st.file_uploader("负荷数据 CSV", type=["csv"], key="forecast_upload")
                if uploaded_file is not None and metadata is not None:
                    try:
                        uploaded_window, upload_summary = _parse_uploaded_data(
                            uploaded_file.getvalue(),
                            metadata["bus_columns"],
                        )
                        st.caption(
                            f"{upload_summary['rows']} 条 · {upload_summary['nodes']} 节点 · "
                            f"截至 {upload_summary['end']:%m-%d %H:%M}"
                        )
                    except ValueError as exc:
                        upload_error = str(exc)
                        st.error(upload_error)

            long_horizon = st.select_slider(
                "长期趋势窗口",
                options=LONG_HORIZONS,
                value=30,
                format_func=lambda value: f"{value} 天",
            )
            short_horizon = st.select_slider(
                "短时预测窗口",
                options=SHORT_HORIZONS,
                value=60,
                format_func=lambda value: f"{value} 分钟",
            )
            run_disabled = not service_ready or (input_mode == "upload" and uploaded_window is None)
            run_clicked = st.button(
                "运行 Tri_Mamba 预测",
                type="primary",
                use_container_width=True,
                disabled=run_disabled,
                key="run_tri_mamba",
            )
            if not service_ready:
                st.caption("推理服务未连接")

        if run_clicked:
            payload: dict[str, Any] = {
                "mode": input_mode,
                "origin": origin,
                "short_horizon_minutes": int(short_horizon),
                "long_horizon_days": int(long_horizon),
            }
            if input_mode == "upload" and uploaded_window is not None and metadata is not None:
                payload["input_times"] = uploaded_window["Time"].astype(str).tolist()
                payload["input_loads"] = uploaded_window[metadata["bus_columns"]].to_numpy().tolist()
            result = _run_job(payload)
            if result is not None:
                st.session_state["tri_mamba_result"] = result

    result = st.session_state.get("tri_mamba_result")

    if result is not None:
        long_result = result["long"]
        short_result = result["short"]
        long_metrics = long_result["metrics"]
        short_metrics = short_result["metrics"]
        result_long_horizon = int(result.get("long_horizon_days", long_horizon))
        validation = short_metrics.get("validation")
        metrics = [
            {
                "label": "长期峰值负荷",
                "value": f"{long_metrics['city_peak_load_mw']:.0f}",
                "unit": "MW",
                "trend": f"{result_long_horizon}天趋势推演",
            },
            {
                "label": "区域最大变化",
                "value": f"{long_metrics['growth_max']:.1f}",
                "unit": "%",
                "trend": "辅助供电能力校核",
            },
            {
                "label": "短时高负荷节点",
                "value": str(short_metrics["top_bus"]),
                "unit": "",
                "trend": f"{short_metrics['warning_minute']}分钟{short_metrics['warning_status']}",
            },
            {
                "label": "回放 WMAPE",
                "value": f"{validation['wmape']:.2f}" if validation else "--",
                "unit": "%" if validation else "",
                "trend": "现场计算" if validation else "上传模式无真实值",
            },
        ]
        with left:
            with st.container(border=True):
                render_section_header("本次结果", "RESULT")
                metric_grid(metrics, live=True, render_key=result["run_id"])
    else:
        long_result = short_result = long_metrics = short_metrics = None

    with center:
        with st.container(border=True):
            render_section_header("电网负荷与时空趋势预测", "ONLINE FORECAST")
            st.markdown(
                "<div class='forecast-bridge-strip'>Tri_Mamba 在线推理 · 147 节点 · 15 分钟粒度</div>",
                unsafe_allow_html=True,
            )
            if result is None:
                _render_empty_state(health)
            else:
                tab_long, tab_short = st.tabs(["长期趋势 · 规划输入", "短时预测 · 调度输入"])
                with tab_long:
                    trend = pd.DataFrame(long_result["trend"])
                    region_summary = pd.DataFrame(long_result["region_summary"])
                    city_points = pd.DataFrame(long_result["city_points"])
                    top_chart, side_chart = st.columns([1.35, 1], gap="large")
                    with top_chart:
                        render_long_term_forecast(trend, height=360)
                    with side_chart:
                        render_region_growth(region_summary, height=360)
                    render_city_demand_map(city_points, height=420)
                    st.dataframe(
                        _format_region_table(region_summary),
                        use_container_width=True,
                        hide_index=True,
                    )
                    _render_action_card(
                        "长期趋势结论",
                        long_metrics["conclusion"],
                        "station_planning",
                        "进入选址规划",
                        "forecast_to_station_planning",
                        {
                            "run_id": result["run_id"],
                            "source": "long_term",
                            "regions": long_result["region_summary"],
                        },
                    )

                with tab_short:
                    timeline = pd.DataFrame(short_result["timeline"])
                    bus_rank = pd.DataFrame(short_result["bus_rank"])
                    top_chart, side_chart = st.columns([1.35, 1], gap="large")
                    with top_chart:
                        render_short_term_forecast(timeline, height=360)
                    with side_chart:
                        render_bus_risk(bus_rank, height=360)
                    bus_table = bus_rank[[
                        "bus_id",
                        "bus_type",
                        "region_label",
                        "predicted_load_mw",
                        "load_index",
                        "status",
                    ]].copy()
                    bus_table = bus_table.rename(columns={
                        "bus_id": "电网节点",
                        "bus_type": "负荷类型",
                        "region_label": "片区",
                        "predicted_load_mw": "预测峰值(MW)",
                        "load_index": "负荷指数",
                        "status": "状态",
                    })
                    bus_table["预测峰值(MW)"] = bus_table["预测峰值(MW)"].round(2)
                    bus_table["负荷指数"] = bus_table["负荷指数"].round(3)
                    st.dataframe(bus_table, use_container_width=True, hide_index=True)
                    _render_action_card(
                        "短时预测结论",
                        short_metrics["conclusion"],
                        "dynamic_pricing",
                        "进入实时调度",
                        "forecast_to_dynamic_pricing",
                        {
                            "run_id": result["run_id"],
                            "source": "short_term",
                            "bus_rank": short_result["bus_rank"],
                        },
                    )
                render_section_note("长期结果输出区域与节点负荷趋势，短时结果输出高负荷节点和回放误差。")

    with right:
        with st.container(border=True):
            render_section_header("算法状态", "SERVICE")
            render_status_list([
                (
                    "推理服务",
                    "在线" if service_ready else "离线",
                    "green" if service_ready else "amber",
                ),
                ("模型", health.get("model") or "Tri_Mamba", "cyan"),
                ("设备", health.get("device") or "--", "green" if service_ready else "amber"),
                ("数据节点", "147 Bus", "cyan"),
            ])

        if result is not None:
            with st.container(border=True):
                render_section_header("运行凭证", "AUDIT")
                _render_run_receipt(result)
            with st.container(border=True):
                render_section_header("结果日志", "ALERT")
                render_alert_list([
                    ("LONG", f"规划关注片区：{long_metrics['candidate_regions']}"),
                    (
                        "SHORT",
                        f"{short_metrics['top_bus']} · 指数 {short_metrics['peak_load_index']:.2f}",
                    ),
                    ("FILE", result["artifact_dir"]),
                ])
        else:
            with st.container(border=True):
                render_section_header("运行队列", "STATUS")
                render_status_list([
                    ("输入数据", "待提交", "amber"),
                    ("短时预测", "待运行", "cyan"),
                    ("长期趋势", "待运行", "cyan"),
                    ("结果文件", "待生成", "amber"),
                ])

        st.markdown(
            """
            <div class="forecast-link-map">
                <span>负荷预测</span><b>→</b><span>站点规划</span><br/>
                <em>区域趋势 / 高负荷节点</em><br/>
                <span>负荷预测</span><b>→</b><span>实时调度</span><br/>
                <em>短时供电压力 / 调度输入</em>
            </div>
            """,
            unsafe_allow_html=True,
        )
