from __future__ import annotations

import pandas as pd
import streamlit as st

from data.station_planning_data import CHARGER_POWER

PHASE_OPTIONS = ["优化阶段一", "优化阶段二", "扩容演化"]

DISPLAY_MODE_OPTIONS = ["chart", "details"]


def render_phase_selector(current: str = "优化阶段一") -> str:

    sel = st.segmented_control(
        "优化阶段",
        options=PHASE_OPTIONS,
        selection_mode="single",
        default=current if current in PHASE_OPTIONS else PHASE_OPTIONS[0],
        key="station_phase_selector",
        label_visibility="collapsed",
    )
    return sel if sel is not None else current

def render_kpi_group(
    total_stations: int,
    total_power_kw: float,
    total_areas: int,
    total_chargers: float,
) -> None:
    main_total = total_stations
    main_power = total_power_kw
    sub_areas = total_areas
    sub_chargers = int(total_chargers) if isinstance(total_chargers, float) else total_chargers

    st.markdown(
        f"""
        <div class="station-kpi-group">
            <div class="station-main-kpi">
                <div class="station-main-kpi-icon">🏭</div>
                <div class="station-main-kpi-label">当前阶段充电站总数</div>
                <div class="station-main-kpi-value">{main_total:,}<span class="station-main-kpi-unit">座</span></div>
                <div class="station-main-kpi-desc">优化布局内有效充电站数量</div>
            </div>
            <div class="station-main-kpi">
                <div class="station-main-kpi-icon">⚡</div>
                <div class="station-main-kpi-label">系统总充电功率</div>
                <div class="station-main-kpi-value">{main_power:,.1f}<span class="station-main-kpi-unit">kW</span></div>
                <div class="station-main-kpi-desc">全部充电桩额定总输出功率</div>
            </div>
            <div class="station-sub-kpi">
                <div class="station-sub-kpi-label">📍 服务区数量</div>
                <div class="station-sub-kpi-value">{sub_areas}</div>
            </div>
            <div class="station-sub-kpi">
                <div class="station-sub-kpi-label">🔌 充电桩总数</div>
                <div class="station-sub-kpi-value">{sub_chargers:,.0f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_service_area_selector(
    display_df: pd.DataFrame,
    selected_area: int | None,
) -> int | None:
    """下拉框选择服务区. 返回选中的服务区 ID."""
    area_ids = sorted(display_df["服务区ID"].unique().tolist())
    area_labels = [f"服务区 {a}" for a in area_ids]

    if selected_area is not None:
        try:
            idx = area_ids.index(selected_area)
        except ValueError:
            idx = 0
    else:
        idx = 0

    chosen_label = st.selectbox(
        "选择服务区",
        options=area_labels,
        index=idx,
        key="station_area_selector",
    )
    chosen_id = area_ids[area_labels.index(chosen_label)]
    st.caption(f"已选服务区 {chosen_id}，地图悬停可查看站点详情")
    return chosen_id

def render_service_area_detail(
    area_row: pd.Series | None,
    stations_in_area: pd.DataFrame,
    view_mode: str,
) -> None:
    """渲染选中服务区的详细信息面板."""
    if area_row is None:
        st.info("点击地图中的服务区以查看详情。")
        return

    area_id = int(area_row["服务区ID"])
    pdn_node = area_row["PDN节点"]

    s1 = int(area_row["充电桩数_阶段1"])
    s2 = int(area_row["充电桩数_阶段2"])
    exp = int(area_row["充电桩扩容数"])
    # 当前阶段对应的桩数与功率 (与旧项目一致: 按所选阶段展示, 而非固定取 s2)
    phase_chargers = {
        "优化阶段一": s1,
        "优化阶段二": s2,
        "扩容演化": exp,
    }.get(view_mode, s1)
    phase_power = phase_chargers * CHARGER_POWER
    station_count = len(stations_in_area)

    bar_max = max(s1, s2, exp, 1)

    def _bar(val: int, color: str) -> str:
        pct = max(4, round(val / bar_max * 100))
        return (
            f'<div class="sp-bar-track">'
            f'<div class="sp-bar-fill" style="width:{pct}%;background:{color};"></div>'
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="service-area-detail">
            <div class="detail-header">
                <span class="detail-badge">服务区 {area_id}</span>
                <span class="detail-pdn">PDN · {pdn_node}</span>
            </div>
            <div class="detail-stat-row">
                <div class="detail-stat">
                    <div class="detail-stat-val">{station_count}</div>
                    <div class="detail-stat-lbl">当前阶段充电站</div>
                </div>
                <div class="detail-stat">
                    <div class="detail-stat-val">{phase_chargers}</div>
                    <div class="detail-stat-lbl">当前阶段充电桩</div>
                </div>
                <div class="detail-stat">
                    <div class="detail-stat-val">{phase_power:,.0f}</div>
                    <div class="detail-stat-lbl">当前阶段功率 kW</div>
                </div>
            </div>
            <div class="detail-phase">
                <div class="detail-phase-row">
                    <span class="dot dot-s1"></span>
                    <span class="detail-phase-name">阶段一总充电桩数</span>
                    <span class="detail-phase-val">{s1} 个 · {s1*CHARGER_POWER:.1f} kW</span>
                </div>
                {_bar(s1, "#28d7ff")}
                <div class="detail-phase-row">
                    <span class="dot dot-s2"></span>
                    <span class="detail-phase-name">阶段二总充电桩数</span>
                    <span class="detail-phase-val">{s2} 个 · {s2*CHARGER_POWER:.1f} kW</span>
                </div>
                {_bar(s2, "#32f6a7")}
                <div class="detail-phase-row">
                    <span class="dot dot-exp"></span>
                    <span class="detail-phase-name">总新增充电桩数</span>
                    <span class="detail-phase-val">{exp} 个 · {exp*CHARGER_POWER:.1f} kW</span>
                </div>
                {_bar(exp, "#ffbc57")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not stations_in_area.empty:
        display_cols = stations_in_area[
            ["充电站ID", "lon", "lat", "CapacityS1", "CapacityS2", "CapacityExpansion"]
        ].copy()
        for c in ["CapacityS1", "CapacityS2", "CapacityExpansion"]:
            display_cols[c] = display_cols[c].fillna(0).astype(int)

        rows_html = ""
        for _, r in display_cols.iterrows():
            rows_html += (
                "<tr>"
                f'<td class="cell-id">{int(r["充电站ID"])}</td>'
                f'<td class="cell-coord">{r["lon"]:.4f}</td>'
                f'<td class="cell-coord">{r["lat"]:.4f}</td>'
                f'<td class="cell-s1">{int(r["CapacityS1"])}</td>'
                f'<td class="cell-s2">{int(r["CapacityS2"])}</td>'
                f'<td class="cell-exp">{int(r["CapacityExpansion"])}</td>'
                "</tr>"
            )

        st.markdown(
            f"""
            <div class="sp-table-wrap">
                <div class="sp-table-caption">
                    <span class="sp-table-title">站点明细</span>
                    <span class="sp-table-count">{view_mode} · 共 {len(display_cols)} 个站点</span>
                </div>
                <div class="sp-table-scroll">
                    <table class="sp-table">
                        <thead>
                            <tr>
                                <th>充电站ID</th>
                                <th class="th-coord">经度</th>
                                <th class="th-coord">纬度</th>
                                <th class="th-s1">阶段一充电桩数</th>
                                <th class="th-s2">阶段二充电桩数</th>
                                <th class="th-exp">新增充电桩数</th>
                            </tr>
                        </thead>
                        <tbody>
                            {rows_html}
                        </tbody>
                    </table>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("当前阶段内该服务区无充电站。")

def render_level_legend(level_data: list[dict]) -> None:
    """渲染等级分布横向图例条 (用于全宽顶部)."""
    if not level_data:
        st.caption("暂无等级数据")
        return

    chips = "".join(
        f'<div class="level-chip" style="border-left-color:{lv["color"]};">'
        f'<span class="level-chip-dot" style="background:{lv["color"]};"></span>'
        f'<span class="level-chip-name">{lv["name"]}</span>'
        f'<span class="level-chip-count" style="color:{lv["color"]};">{lv["count"]}</span>'
        f'<span class="level-chip-range">{lv["range_text"]}</span>'
        f"</div>"
        for lv in level_data
    )
    st.markdown(
        f'<div class="level-chip-row">{chips}</div>',
        unsafe_allow_html=True,
    )
