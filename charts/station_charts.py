from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from data.station_planning_data import PIE_LEVEL_COLORS, STATION_LEVELS

PLOT_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"

def render_station_level_pie(
    filtered_df: pd.DataFrame,
    view_mode: str,
) -> None:
    cap_field = _capacity_field_for(view_mode)
    stage_name = _stage_name(view_mode)

    # ── 统计四级数量 ──
    level_stats: list[dict] = []
    level_names = [
        ("level1", "一级充电站", PIE_LEVEL_COLORS[0]),
        ("level2", "二级充电站", PIE_LEVEL_COLORS[1]),
        ("level3", "三级充电站", PIE_LEVEL_COLORS[2]),
        ("level4", "四级充电站", PIE_LEVEL_COLORS[3]),
    ]

    for level_key, level_name, color in level_names:
        cfg = STATION_LEVELS[level_key]
        if level_key == "level1":
            count = len(filtered_df[filtered_df[cap_field] >= cfg["min"]])
            range_text = f"≥{cfg['min']}桩"
        else:
            count = len(
                filtered_df[
                    (filtered_df[cap_field] >= cfg["min"])
                    & (filtered_df[cap_field] < cfg["max"])
                ]
            )
            range_text = f"{cfg['min']}-{cfg['max']}桩"

        level_stats.append({
            "等级": level_name,
            "容量范围": range_text,
            "数量": count,
            "颜色": color,
        })

    stats_df = pd.DataFrame(level_stats)
    stats_df = stats_df[stats_df["数量"] > 0]

    if stats_df.empty:
        st.caption("暂无数据")
        return

    total_stations = int(stats_df["数量"].sum())

    MIN_PERCENT = 0.02
    MAX_PULL = 0.25
    BASE_PULL = 0.05

    stats_df["原始占比"] = stats_df["数量"] / total_stations
    stats_df["绘制数值"] = stats_df.apply(
        lambda row: max(row["数量"], total_stations * MIN_PERCENT), axis=1
    )
    stats_df["pull"] = stats_df["原始占比"].apply(
        lambda p: (
            BASE_PULL + (MAX_PULL - BASE_PULL) * (1 - p / MIN_PERCENT)
            if p < MIN_PERCENT
            else BASE_PULL
        )
    )
    stats_df["标签"] = stats_df.apply(
        lambda row: f"{row['等级']}<br>{row['原始占比']:.1%}", axis=1
    )

    fig = px.pie(
        stats_df,
        values="绘制数值",
        names="等级",
        color="等级",
        color_discrete_map=dict(zip(stats_df["等级"], stats_df["颜色"])),
    )

    fig.update_traces(
        text=stats_df["标签"],
        textposition="outside",
        textinfo="text",
        textfont=dict(size=11, color="#d9f7ff", family="Microsoft YaHei", weight="bold"),
        pull=stats_df["pull"].tolist(),
        rotation=90,
        sort=False,
        showlegend=True,
        hoverinfo="none",
        marker=dict(
            colors=stats_df["颜色"],
            line=dict(color="rgba(4,14,32,0.8)", width=2.5),
        ),
        domain=dict(x=[0.14, 0.86], y=[0.18, 0.86]),
    )

    fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=60, b=60),
        uniformtext=dict(mode="show", minsize=10),
        title=dict(
            text=(
                f"<span style='font-size:12px;color:#89acc5;'>"
                f"{stage_name} · 总计 {total_stations:,} 座"
                f"</span>"
            ),
            x=0.5,
            y=0.97,
            xanchor="center",
            yanchor="top",
            font=dict(size=14, color="#d9f7ff"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(4,20,40,0.75)",
            bordercolor="rgba(40,215,255,0.25)",
            borderwidth=1.5,
            font=dict(size=13, color="#b9dfff"),
            itemwidth=40,
            itemsizing="constant",
            tracegroupgap=8,
        ),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )

def _capacity_field_for(view_mode: str) -> str:
    return {
        "优化阶段一": "CapacityS1",
        "优化阶段二": "CapacityS2",
        "扩容演化": "CapacityExpansion",
    }[view_mode]


def _stage_name(view_mode: str) -> str:
    return {
        "优化阶段一": "阶段一",
        "优化阶段二": "阶段二",
        "扩容演化": "扩容规划",
    }[view_mode]
