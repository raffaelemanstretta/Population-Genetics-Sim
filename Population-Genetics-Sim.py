import io
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# 9 symmetric presets ordered from High presence of AA (q=0.50%) to High presence of aa (q=99.50%).
# Numeric percentages remain internal; the UI displays only the descriptive label.
PCT_A_PRESETS: list[tuple[float, str]] = [
    (0.50, "High presence of AA"),
    (1.00, "Very high AA, trace aa"),
    (5.00, "Predominantly AA"),
    (15.00, "Mostly AA, noticeable Aa"),
    (50.00, "Balanced AA and aa"),
    (85.00, "Mostly aa, noticeable Aa"),
    (95.00, "Predominantly aa"),
    (99.00, "Very high aa, trace AA"),
    (99.50, "High presence of aa"),
]

# Selection presets ordered from high positive selection / increased fitness (s = -0.50)
# through yellow-tinted greens to yellow (neutral, s = 0.00), then orange to red (high negative selection, s = +0.50).
SELECTION_PRESETS: list[dict[str, object]] = [
    {
        "s": -0.50,
        "label": "High positive selection",
        "bg": "#8fb85a",
        "outline": "#5d822d",
        "fg": "#182409",
    },
    {
        "s": -0.10,
        "label": "Moderate positive selection",
        "bg": "#a9c972",
        "outline": "#70943e",
        "fg": "#1e2b0c",
    },
    {
        "s": -0.02,
        "label": "Low positive selection",
        "bg": "#c5db92",
        "outline": "#8ba84e",
        "fg": "#243010",
    },
    {
        "s": 0.00,
        "label": "Neutral",
        "bg": "#e3cf7b",
        "outline": "#b39a34",
        "fg": "#2b2305",
    },
    {
        "s": 0.02,
        "label": "Low negative selection",
        "bg": "#ebb67a",
        "outline": "#c28038",
        "fg": "#361e06",
    },
    {
        "s": 0.10,
        "label": "Moderate negative selection",
        "bg": "#e38f6b",
        "outline": "#b85a32",
        "fg": "#361205",
    },
    {
        "s": 0.50,
        "label": "High negative selection",
        "bg": "#cf6b63",
        "outline": "#9e3b33",
        "fg": "#2e0b08",
    },
]

# Pale genotype colors shared across the starting bar, timeline plot, and pie charts
GENOTYPE_COLORS: dict[str, str] = {
    "AA": "#9bb7d4",
    "Aa": "#9fd3c7",
    "aa": "#f3dfa2",
}

DEFAULT_GENERATIONS: int = 1000


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r, g, b = (max(0, min(255, round(c))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _lerp_hex(c1: str, c2: str, t: float) -> str:
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    return _rgb_to_hex((r1 + (r2 - r1) * t, g1 + (g2 - g1) * t, b1 + (b2 - b1) * t))


def _build_section1_gradient(num_steps: int) -> list[tuple[str, str]]:
    """Interpolates AA blue (top) -> Aa green (middle) -> aa yellow (bottom)."""
    if num_steps <= 1:
        return [(GENOTYPE_COLORS["Aa"], "#5a7d75")]
    mid = (num_steps - 1) / 2.0
    palette: list[tuple[str, str]] = []
    for i in range(num_steps):
        if i <= mid:
            t = i / mid if mid > 0 else 0.0
            fill = _lerp_hex(GENOTYPE_COLORS["AA"], GENOTYPE_COLORS["Aa"], t)
        else:
            t = (i - mid) / (num_steps - 1 - mid) if (num_steps - 1 - mid) > 0 else 0.0
            fill = _lerp_hex(GENOTYPE_COLORS["Aa"], GENOTYPE_COLORS["aa"], t)
        r, g, b = _hex_to_rgb(fill)
        border = _rgb_to_hex((r * 0.68, g * 0.68, b * 0.68))
        palette.append((fill, border))
    return palette


def _format_freq(val: float) -> str:
    return f"{val:.2f}"


def _format_pct(val: float) -> str:
    pct = val * 100.0
    formatted = f"{pct:.2f}%"
    if val > 0.0 and formatted in ("0.00%", "100.00%"):
        return f"~{formatted}"
    return formatted


class InitialGenotypes:
    """Sets initial allele frequencies and Hardy-Weinberg genotype proportions from a chosen starting preset."""

    def __init__(self, pct_a: float = 50.0, category: str = "Balanced AA and aa"):
        self.pct_a = pct_a
        self.category = category
        self.q: float = pct_a / 100.0
        self.p: float = 1.0 - self.q
        self.AA: float = self.p * self.p
        self.Aa: float = 2.0 * self.p * self.q
        self.aa: float = self.q * self.q

    def set_from_preset(self, pct_a: float, category: str) -> None:
        self.pct_a = pct_a
        self.category = category
        self.q = self.pct_a / 100.0
        self.p = 1.0 - self.q
        self.AA = self.p * self.p
        self.Aa = 2.0 * self.p * self.q
        self.aa = self.q * self.q

    @staticmethod
    def _prompt_choice(prompt: str, num_options: int) -> int:
        while True:
            raw = input(prompt).strip()
            try:
                idx = int(raw)
            except ValueError:
                print(f"Invalid input. Please enter a number from 1 to {num_options}.")
                continue

            if not (1 <= idx <= num_options):
                print(f"Invalid choice. Please pick an option between 1 and {num_options}.")
                continue

            return idx - 1

    def input_genotypes(self) -> None:
        print("\nChoose the initial population composition:")
        for i, (_, label) in enumerate(PCT_A_PRESETS, start=1):
            print(f"  {i:2d}. {label}")

        choice_idx = self._prompt_choice(
            f"Select an option (1-{len(PCT_A_PRESETS)}): ", len(PCT_A_PRESETS)
        )
        pct_a, category = PCT_A_PRESETS[choice_idx]
        self.set_from_preset(pct_a, category)


class SelectionValues:
    """Stores the selection coefficients and descriptive labels chosen for genotypes AA, Aa, and aa."""

    def __init__(
        self,
        SAA: float = 0.0,
        SAa: float = 0.0,
        Saa: float = 0.0,
        SAA_label: str = "Neutral",
        SAa_label: str = "Neutral",
        Saa_label: str = "Neutral",
    ):
        self.SAA = SAA
        self.SAa = SAa
        self.Saa = Saa
        self.SAA_label = SAA_label
        self.SAa_label = SAa_label
        self.Saa_label = Saa_label

    @staticmethod
    def _prompt_preset(genotype_name: str) -> tuple[float, str]:
        print(f"\nChoose selection preset for {genotype_name}:")
        for i, preset in enumerate(SELECTION_PRESETS, start=1):
            print(f"  {i}. {preset['label']}")

        while True:
            raw = input(f"Select preset for {genotype_name} (1-{len(SELECTION_PRESETS)}): ").strip()
            try:
                idx = int(raw)
            except ValueError:
                print(f"Invalid input. Please enter a number from 1 to {len(SELECTION_PRESETS)}.")
                continue

            if not (1 <= idx <= len(SELECTION_PRESETS)):
                print(f"Invalid choice. Please pick an option between 1 and {len(SELECTION_PRESETS)}.")
                continue

            chosen = SELECTION_PRESETS[idx - 1]
            return float(chosen["s"]), str(chosen["label"])

    def input_values(self) -> None:
        self.SAA, self.SAA_label = self._prompt_preset("AA")
        self.SAa, self.SAa_label = self._prompt_preset("Aa")
        self.Saa, self.Saa_label = self._prompt_preset("aa")


class Generations:
    """Stores and assigns the total number of generations to run in the simulation."""

    def __init__(self, GEN: int = DEFAULT_GENERATIONS):
        self.GEN = GEN

    def input_generations(self) -> None:
        self.GEN = DEFAULT_GENERATIONS


class SelectionType:
    """Holds and prints the descriptive selection categories assigned to each genotype."""

    def __init__(self, selection_values: SelectionValues):
        self.SAA = selection_values.SAA
        self.SAa = selection_values.SAa
        self.Saa = selection_values.Saa
        self.SAA_label = selection_values.SAA_label
        self.SAa_label = selection_values.SAa_label
        self.Saa_label = selection_values.Saa_label

    def print_info(self) -> None:
        summary = [
            ("AA", self.SAA_label),
            ("Aa", self.SAa_label),
            ("aa", self.Saa_label),
        ]
        for geno, category in summary:
            print(f"Genotype {geno}: {category}")


class AlleleFrequency:
    """Computes allele frequencies p and q from genotype counts."""

    def __init__(self, AA: float = 0.0, Aa: float = 0.0, aa: float = 0.0):
        self.AA = AA
        self.Aa = Aa
        self.aa = aa
        self.p: float = 0.0
        self.q: float = 0.0

    def calculate(self) -> None:
        total = self.AA + self.Aa + self.aa
        if total <= 0:
            self.p = 0.0
            self.q = 0.0
            return

        self.p = (2 * self.AA + self.Aa) / (2 * total)
        self.q = (2 * self.aa + self.Aa) / (2 * total)


class FitnessCalculator:
    """Computes non-negative genotype fitness values using W = 1 - s."""

    def __init__(self, SAA: float = 0.0, SAa: float = 0.0, Saa: float = 0.0):
        self.SAA = SAA
        self.SAa = SAa
        self.Saa = Saa
        self.WAA: float = 1.0
        self.WAa: float = 1.0
        self.Waa: float = 1.0

    def calculate(self) -> None:
        self.WAA = max(0.0, 1.0 - self.SAA)
        self.WAa = max(0.0, 1.0 - self.SAa)
        self.Waa = max(0.0, 1.0 - self.Saa)


class NewGenotypeCount:
    """Advances one generation by weighting genotype frequencies by fitness and updating allele frequencies."""

    def __init__(
        self,
        p: float = 0.0,
        q: float = 0.0,
        WAA: float = 0.0,
        WAa: float = 0.0,
        Waa: float = 0.0,
        Wtot: float = 0.0,
        pnew: float = 0.0,
        qnew: float = 0.0,
    ):
        self.WAA = WAA
        self.WAa = WAa
        self.Waa = Waa
        self.p = p
        self.q = q
        self.Wtot: float = Wtot
        self.RawAA: float = 0.0
        self.RawAa: float = 0.0
        self.Rawaa: float = 0.0
        self.pnew: float = pnew
        self.qnew: float = qnew

    def calculate(self) -> None:
        self.RawAA = self.p * self.p * self.WAA
        self.RawAa = 2 * self.p * self.q * self.WAa
        self.Rawaa = self.q * self.q * self.Waa
        total = self.RawAA + self.RawAa + self.Rawaa
        if total <= 0:
            self.Wtot = total
            self.pnew = 0.0
            self.qnew = 0.0
            return

        self.Wtot = total
        self.pnew = (self.RawAA + self.RawAa / 2) / self.Wtot
        self.qnew = (self.Rawaa + self.RawAa / 2) / self.Wtot


class GenotypeLinePlotter:
    """Records genotype proportions across generations and renders a stacked area timeline chart."""

    def __init__(self, output_path: str = "genotype_proportions_line.png"):
        self.output_path = Path(output_path)
        self.history: list[tuple[int, float, float, float]] = []

    def record(self, generation: int, count_AA: float, count_Aa: float, count_aa: float) -> None:
        total = count_AA + count_Aa + count_aa
        if total <= 0:
            prop_AA = prop_Aa = prop_aa = 0.0
        else:
            prop_AA = count_AA / total
            prop_Aa = count_Aa / total
            prop_aa = count_aa / total
        self.history.append((generation, prop_AA, prop_Aa, prop_aa))

    def build_figure(self, max_generation: int | None = None) -> plt.Figure:
        if not self.history:
            raise ValueError("No history recorded before building figure.")

        filtered = (
            self.history
            if max_generation is None
            else [item for item in self.history if item[0] <= max_generation]
        )
        gens = np.array([item[0] for item in filtered], dtype=float)
        prop_Aa = np.array([item[2] for item in filtered], dtype=float)
        prop_aa = np.array([item[3] for item in filtered], dtype=float)

        lower_bound = prop_aa
        upper_bound = prop_aa + prop_Aa
        top_bound = np.ones_like(gens)

        fig, ax = plt.subplots(figsize=(9.5, 5.2))

        ax.fill_between(
            gens,
            0.0,
            lower_bound,
            color=GENOTYPE_COLORS["aa"],
            alpha=0.95,
            label="aa",
        )
        ax.fill_between(
            gens,
            lower_bound,
            upper_bound,
            color=GENOTYPE_COLORS["Aa"],
            alpha=0.95,
            label="Aa",
        )
        ax.fill_between(
            gens,
            upper_bound,
            top_bound,
            color=GENOTYPE_COLORS["AA"],
            alpha=0.95,
            label="AA",
        )

        ax.plot(gens, lower_bound, color="#2b2b2b", linewidth=1.1)
        ax.plot(gens, upper_bound, color="#2b2b2b", linewidth=1.1)

        horizon_label = int(gens[-1])
        ax.set_xlabel("Generation", fontsize=11)
        ax.set_ylabel("Cumulative Proportion", fontsize=11)
        ax.set_xlim(gens[0], gens[-1] if len(gens) > 1 else gens[0] + 1)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(
            f"Genotype Proportions Across Generations (0–{horizon_label})",
            fontsize=13,
            fontweight="bold",
        )

        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc="upper right", frameon=True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        return fig

    def plot(
        self,
        save: bool = True,
        show: bool = False,
        max_generation: int | None = None,
        output_path: str | Path | None = None,
    ) -> Path | None:
        fig = self.build_figure(max_generation=max_generation)
        saved = None
        if save:
            target = Path(output_path) if output_path is not None else self.output_path
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, dpi=150)
            saved = target
        if show:
            plt.show()
        else:
            plt.close(fig)
        return saved


class GenotypePieRowPlotter:
    """Records genotype snapshots at sampled cycles and renders pie charts in 3 rows of 4, 4, and 3."""

    def __init__(self, output_path: str = "genotype_proportions_pies.png"):
        self.output_path = Path(output_path)
        self.snapshots: list[tuple[int, float, float, float]] = []

    @staticmethod
    def sampling_step(total_generations: int) -> int:
        return max(1, total_generations // 10)

    @classmethod
    def should_record(cls, cycle: int, total_generations: int) -> bool:
        if cycle == 0:
            return True
        return cycle % cls.sampling_step(total_generations) == 0

    def record(self, cycle: int, count_AA: float, count_Aa: float, count_aa: float) -> None:
        total = count_AA + count_Aa + count_aa
        if total <= 0:
            freq_AA = freq_Aa = freq_aa = 0.0
        else:
            freq_AA = count_AA / total
            freq_Aa = count_Aa / total
            freq_aa = count_aa / total
        self.snapshots.append((cycle, freq_AA, freq_Aa, freq_aa))

    @staticmethod
    def _row_box_coordinates(row_counts: list[int]) -> list[tuple[float, float, float, float]]:
        """Computes [left, bottom, width, height] in figure coordinates for 4, 4, and 3 pies."""
        num_rows = len(row_counts)
        top_limit = 0.90
        bottom_limit = 0.04
        v_gap = 0.045
        row_height = (top_limit - bottom_limit - v_gap * (num_rows - 1)) / num_rows

        left_limit = 0.04
        right_limit = 0.96
        usable_width = right_limit - left_limit
        slot_width = usable_width / 4.0
        h_gap = 0.025
        box_width = slot_width - h_gap

        boxes: list[tuple[float, float, float, float]] = []
        for r_idx, count in enumerate(row_counts):
            bottom = top_limit - (r_idx + 1) * row_height - r_idx * v_gap
            row_span = count * slot_width
            row_start = left_limit + (usable_width - row_span) / 2.0

            for c_idx in range(count):
                left = row_start + c_idx * slot_width + h_gap / 2.0
                boxes.append((left, bottom, box_width, row_height))
        return boxes

    def build_figure(
        self,
        max_generation: int | None = None,
        step: int | None = None,
    ) -> plt.Figure:
        if not self.snapshots:
            raise ValueError("No snapshots recorded before building figure.")

        filtered = (
            self.snapshots
            if max_generation is None
            else [item for item in self.snapshots if item[0] <= max_generation]
        )
        if step is not None:
            effective_step = max(1, step)
            filtered = [item for item in filtered if item[0] % effective_step == 0]

        row_counts = [4, 4, 3]
        boxes = self._row_box_coordinates(row_counts)

        fig = plt.figure(figsize=(12.8, 11.4))
        slice_colors = [
            GENOTYPE_COLORS["AA"],
            GENOTYPE_COLORS["Aa"],
            GENOTYPE_COLORS["aa"],
        ]

        for idx, (gen_val, aa_dom, aa_het, aa_rec) in enumerate(filtered[: len(boxes)]):
            left, bottom, width, height = boxes[idx]
            ax = fig.add_axes([left, bottom, width, height])

            props = np.array([aa_dom, aa_het, aa_rec], dtype=float)
            total = float(np.sum(props))
            if total > 0.0:
                norm_props = props / total
            else:
                norm_props = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)

            # Steady vertical upper radius (12 o'clock), sweeping clockwise: AA -> Aa -> aa
            ax.pie(
                norm_props,
                colors=slice_colors,
                startangle=90.0,
                counterclock=False,
                radius=1.0,
                center=(0.0, 0.0),
                wedgeprops={"edgecolor": "#2b2b2b", "linewidth": 0.9},
            )
            ax.set_xlim(-1.22, 1.22)
            ax.set_ylim(-1.92, 1.12)
            ax.set_aspect("equal")
            ax.axis("off")

            summary_text = (
                f"Gen {gen_val}\n"
                f"AA:{_format_pct(aa_dom)}\n"
                f"Aa:{_format_pct(aa_het)}\n"
                f"aa:{_format_pct(aa_rec)}"
            )
            ax.text(
                0.0,
                -1.10,
                summary_text,
                ha="center",
                va="top",
                fontsize=8.6,
                color="#111111",
                linespacing=1.24,
            )

        horizon_val = filtered[-1][0] if filtered else 0
        fig.suptitle(
            f"Genotype Proportions Across Time Points (0–{horizon_val})",
            fontsize=13,
            fontweight="bold",
            y=0.965,
        )
        return fig

    def plot(
        self,
        save: bool = True,
        show: bool = False,
        max_generation: int | None = None,
        step: int | None = None,
        output_path: str | Path | None = None,
    ) -> Path | None:
        fig = self.build_figure(max_generation=max_generation, step=step)
        saved = None
        if save:
            target = Path(output_path) if output_path is not None else self.output_path
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, dpi=150)
            saved = target
        if show:
            plt.show()
        else:
            plt.close(fig)
        return saved


def run_simulation(
    genotypes: InitialGenotypes,
    s_values: SelectionValues,
    total_generations: int = DEFAULT_GENERATIONS,
) -> tuple[GenotypeLinePlotter, GenotypePieRowPlotter, list[dict]]:
    fitness = FitnessCalculator(s_values.SAA, s_values.SAa, s_values.Saa)
    fitness.calculate()

    p, q = genotypes.p, genotypes.q
    init_AA, init_Aa, init_aa = genotypes.AA, genotypes.Aa, genotypes.aa

    line_plotter = GenotypeLinePlotter()
    line_plotter.record(0, init_AA, init_Aa, init_aa)

    pie_plotter = GenotypePieRowPlotter()
    pie_plotter.record(0, init_AA, init_Aa, init_aa)

    history = [
        {
            "generation": 0,
            "initial_category": genotypes.category,
            "p": round(p, 2),
            "q": round(q, 2),
            "freq_AA": round(init_AA, 2),
            "freq_Aa": round(init_Aa, 2),
            "freq_aa": round(init_aa, 2),
            "mean_fitness": None,
        }
    ]

    for gen in range(1, total_generations + 1):
        step = NewGenotypeCount(
            p=p,
            q=q,
            WAA=fitness.WAA,
            WAa=fitness.WAa,
            Waa=fitness.Waa,
        )
        step.calculate()

        if step.Wtot <= 0:
            break

        p, q = step.pnew, step.qnew
        exp_AA = p * p
        exp_Aa = 2 * p * q
        exp_aa = q * q

        line_plotter.record(gen, exp_AA, exp_Aa, exp_aa)

        if gen <= 100 and gen % 10 == 0:
            pie_plotter.record(gen, exp_AA, exp_Aa, exp_aa)
        elif gen % 100 == 0:
            pie_plotter.record(gen, exp_AA, exp_Aa, exp_aa)

        history.append(
            {
                "generation": gen,
                "p": round(p, 2),
                "q": round(q, 2),
                "freq_AA": round(exp_AA, 2),
                "freq_Aa": round(exp_Aa, 2),
                "freq_aa": round(exp_aa, 2),
                "mean_fitness": round(step.Wtot, 2),
            }
        )

    return line_plotter, pie_plotter, history


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _render_vertical_starting_bar(aa_dom: float, aa_het: float, aa_rec: float) -> None:
    """Renders a vertical stacked bar showing starting AA, Aa, and aa percentages."""
    pct_aa = aa_dom * 100.0
    pct_het = aa_het * 100.0
    pct_rec = aa_rec * 100.0

    lbl_aa = _format_pct(aa_dom)
    lbl_het = _format_pct(aa_het)
    lbl_rec = _format_pct(aa_rec)

    html = (
        '<div style="display:flex; flex-direction:column; align-items:center; gap:8px; margin:8px 0;">'
        '<div style="display:flex; flex-direction:column; width:77px; height:535px; '
        'border:1.5px solid #2b2b2b; border-radius:6px; overflow:hidden;">'
        f'<div style="height:{pct_aa:.2f}%; background-color:{GENOTYPE_COLORS["AA"]}; '
        'display:flex; align-items:center; justify-content:center; font-size:0.72rem; '
        f'font-weight:600; color:#111111; overflow:hidden;" title="AA: {lbl_aa}">'
        f'{f"AA {lbl_aa}" if pct_aa >= 10.0 else ""}</div>'
        f'<div style="height:{pct_het:.2f}%; background-color:{GENOTYPE_COLORS["Aa"]}; '
        'display:flex; align-items:center; justify-content:center; font-size:0.72rem; '
        f'font-weight:600; color:#111111; overflow:hidden;" title="Aa: {lbl_het}">'
        f'{f"Aa {lbl_het}" if pct_het >= 10.0 else ""}</div>'
        f'<div style="height:{pct_rec:.2f}%; background-color:{GENOTYPE_COLORS["aa"]}; '
        'display:flex; align-items:center; justify-content:center; font-size:0.72rem; '
        f'font-weight:600; color:#111111; overflow:hidden;" title="aa: {lbl_rec}">'
        f'{f"aa {lbl_rec}" if pct_rec >= 10.0 else ""}</div>'
        "</div>"
        '<div style="font-size:0.80rem; line-height:1.45; text-align:left; width:100%; max-width:150px;">'
        f'<div><span style="display:inline-block;width:10px;height:10px;background:{GENOTYPE_COLORS["AA"]};'
        f'border:1px solid #2b2b2b;margin-right:5px;"></span>AA: <b>{lbl_aa}</b></div>'
        f'<div><span style="display:inline-block;width:10px;height:10px;background:{GENOTYPE_COLORS["Aa"]};'
        f'border:1px solid #2b2b2b;margin-right:5px;"></span>Aa: <b>{lbl_het}</b></div>'
        f'<div><span style="display:inline-block;width:10px;height:10px;background:{GENOTYPE_COLORS["aa"]};'
        f'border:1px solid #2b2b2b;margin-right:5px;"></span>aa: <b>{lbl_rec}</b></div>'
        "</div></div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def _render_final_frequencies(
    generation: int,
    freq_aa_dom: float,
    freq_aa_het: float,
    freq_aa_rec: float,
) -> None:
    """Renders Final frequencies with genotype labels and colored dots next to each value."""
    rows = [
        ("Homozygous Dominant (AA)", _format_pct(freq_aa_dom), GENOTYPE_COLORS["AA"]),
        ("Heterozygous (Aa)", _format_pct(freq_aa_het), GENOTYPE_COLORS["Aa"]),
        ("Homozygous Recessive (aa)", _format_pct(freq_aa_rec), GENOTYPE_COLORS["aa"]),
    ]
    rows_html = "".join(
        '<div style="display:flex; justify-content:space-between; align-items:center; '
        'padding:7px 10px; border:1px solid #d6dce2; border-radius:6px; background:#fafbfc; gap:8px;">'
        f'<span style="font-size:0.88rem; font-weight:600; color:#212529;">{label}</span>'
        '<span style="display:inline-flex; align-items:center; gap:7px; '
        f'font-size:0.95rem; font-weight:700; color:#111111;">{pct_str}'
        '<span style="display:inline-block; width:12px; height:12px; border-radius:50%; '
        f'background-color:{dot_color}; border:1.2px solid #2b2b2b; flex-shrink:0;"></span>'
        "</span></div>"
        for label, pct_str, dot_color in rows
    )
    panel_html = (
        '<div style="margin-top:24px; padding:12px 14px; border:1px solid #cbd2d9; '
        'border-radius:8px; background:#ffffff;">'
        f'<div style="font-weight:700; font-size:1.0rem; margin-bottom:10px; color:#111111;">'
        f"Final frequencies (Gen {generation})</div>"
        f'<div style="display:flex; flex-direction:column; gap:8px;">{rows_html}</div>'
        "</div>"
    )
    st.markdown(panel_html, unsafe_allow_html=True)


def run_streamlit_app() -> None:
    st.set_page_config(page_title="Population Genetics Simulator", layout="wide")
    st.title("Population Genetics: Natural Selection Simulator")

    st.markdown(
        """
        <style>
        .inputs-box-title {
            font-weight: 700;
            font-size: 1.22rem;
            margin-bottom: 10px;
            color: #111111;
        }
        .section-title {
            font-weight: 700;
            font-size: 1.05rem;
            margin-bottom: 8px;
        }
        .geno-col-box {
            text-align: center;
            font-weight: 700;
            font-size: 0.92rem;
            padding: 6px 8px;
            border-radius: 6px;
            border: 1.5px solid #2b2b2b;
            color: #111111;
            margin-bottom: 6px;
        }
        .v-divider {
            border-left: 1.5px solid #cbd2d9;
            height: 100%;
            min-height: 540px;
            margin: 0 auto;
            width: 0px;
        }
        div[data-testid="stButton"] > button {
            width: 100%;
            border-radius: 6px;
            font-weight: 600;
            padding: 0.35rem 0.45rem;
            font-size: 0.84rem;
            line-height: 1.2;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "pop_preset_idx" not in st.session_state:
        st.session_state["pop_preset_idx"] = 4  # "Balanced AA and aa"
    if "sel_AA_idx" not in st.session_state:
        st.session_state["sel_AA_idx"] = 3  # Neutral
    if "sel_Aa_idx" not in st.session_state:
        st.session_state["sel_Aa_idx"] = 3  # Neutral
    if "sel_aa_idx" not in st.session_state:
        st.session_state["sel_aa_idx"] = 3  # Neutral

    sec1_gradient = _build_section1_gradient(len(PCT_A_PRESETS))

    # --- SECTION 1: Inputs (unified box with unnumbered subsections) ---
    with st.container(border=True):
        st.markdown("<div class='inputs-box-title'>Inputs</div>", unsafe_allow_html=True)
        sec1_col, div_col, sec2_col = st.columns([1.15, 0.04, 1.85], gap="small")

        with div_col:
            st.markdown("<div class='v-divider'></div>", unsafe_allow_html=True)

        # Left subsection: Population Composition (9 stacked buttons + vertical genotype bar)
        with sec1_col:
            st.markdown("<div class='section-title'>Population Composition</div>", unsafe_allow_html=True)
            btns_col, vbar_col = st.columns([1.55, 0.85], vertical_alignment="center")

            with btns_col:
                for idx, (_, label) in enumerate(PCT_A_PRESETS):
                    is_selected = st.session_state["pop_preset_idx"] == idx
                    clicked = st.button(
                        label,
                        key=f"pop_btn_{idx}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                    )
                    grad_fill, grad_border = sec1_gradient[idx]
                    bg = grad_fill if is_selected else "#e6e8eb"
                    border = grad_border if is_selected else "#b8bec6"
                    fg = "#161b18" if is_selected else "#343a40"
                    st.markdown(
                        f"""
                        <style>
                        .st-key-pop_btn_{idx} button {{
                            background-color: {bg} !important;
                            color: {fg} !important;
                            border: {'2px solid ' + border if is_selected else '1px solid ' + border} !important;
                            opacity: 1.0 !important;
                        }}
                        </style>
                        """,
                        unsafe_allow_html=True,
                    )
                    if clicked:
                        st.session_state["pop_preset_idx"] = idx
                        st.rerun()

            selected_pct_a, selected_category = PCT_A_PRESETS[st.session_state["pop_preset_idx"]]
            genotypes = InitialGenotypes()
            genotypes.set_from_preset(selected_pct_a, selected_category)

            with vbar_col:
                _render_vertical_starting_bar(genotypes.AA, genotypes.Aa, genotypes.aa)

        # Right subsection: Genotype Selective Pressure (3 columns x selection preset rows)
        with sec2_col:
            st.markdown("<div class='section-title'>Genotype Selective Pressure</div>", unsafe_allow_html=True)
            h_aa, h_het, h_rec = st.columns([1.0, 1.0, 1.0])
            h_aa.markdown(
                f"<div class='geno-col-box' style='background-color:{GENOTYPE_COLORS['AA']};'>Homozygous Dominant (AA)</div>",
                unsafe_allow_html=True,
            )
            h_het.markdown(
                f"<div class='geno-col-box' style='background-color:{GENOTYPE_COLORS['Aa']};'>Heterozygous (Aa)</div>",
                unsafe_allow_html=True,
            )
            h_rec.markdown(
                f"<div class='geno-col-box' style='background-color:{GENOTYPE_COLORS['aa']};'>Homozygous Recessive (aa)</div>",
                unsafe_allow_html=True,
            )

            for row_idx, preset in enumerate(SELECTION_PRESETS):
                btn_label = str(preset["label"])
                bg_color = str(preset["bg"])
                outline_color = str(preset["outline"])
                fg_color = str(preset["fg"])

                c_aa, c_het, c_rec = st.columns([1.0, 1.0, 1.0])
                for col_widget, state_key, geno_tag in [
                    (c_aa, "sel_AA_idx", "AA"),
                    (c_het, "sel_Aa_idx", "Aa"),
                    (c_rec, "sel_aa_idx", "aa"),
                ]:
                    is_selected = st.session_state[state_key] == row_idx
                    display_text = f"✓ {btn_label}" if is_selected else btn_label
                    fill_now = bg_color if is_selected else "#e6e8eb"
                    text_now = fg_color if is_selected else "#2d3339"
                    border_now = f"2.5px solid {outline_color}" if is_selected else f"2px solid {outline_color}"
                    with col_widget:
                        clicked = st.button(
                            display_text,
                            key=f"sel_grid_{geno_tag}_{row_idx}",
                            type="primary" if is_selected else "secondary",
                            use_container_width=True,
                        )
                        st.markdown(
                            f"""
                            <style>
                            .st-key-sel_grid_{geno_tag}_{row_idx} button {{
                                background-color: {fill_now} !important;
                                color: {text_now} !important;
                                border: {border_now} !important;
                                opacity: 1.0 !important;
                            }}
                            </style>
                            """,
                            unsafe_allow_html=True,
                        )
                        if clicked:
                            st.session_state[state_key] = row_idx
                            st.rerun()

    s_aa_preset = SELECTION_PRESETS[st.session_state["sel_AA_idx"]]
    s_het_preset = SELECTION_PRESETS[st.session_state["sel_Aa_idx"]]
    s_rec_preset = SELECTION_PRESETS[st.session_state["sel_aa_idx"]]

    s_values = SelectionValues(
        SAA=float(s_aa_preset["s"]),
        SAa=float(s_het_preset["s"]),
        Saa=float(s_rec_preset["s"]),
        SAA_label=str(s_aa_preset["label"]),
        SAa_label=str(s_het_preset["label"]),
        Saa_label=str(s_rec_preset["label"]),
    )

    st.divider()

    # --- SECTION 2: Live Simulation ---
    line_plotter, pie_plotter, history = run_simulation(
        genotypes=genotypes,
        s_values=s_values,
        total_generations=DEFAULT_GENERATIONS,
    )

    title_col, toggle_col = st.columns([1.25, 3.0], vertical_alignment="center")
    with title_col:
        st.subheader("Live Simulation")
    with toggle_col:
        horizon_choice = st.radio(
            "generations",
            options=["100 generations", "1,000 generations"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
        )
    max_gen = 100 if horizon_choice == "100 generations" else 1000
    pie_step = 10 if max_gen == 100 else 100

    col_timeline, col_final = st.columns([3.0, 1.25], vertical_alignment="top")

    fig_line = line_plotter.build_figure(max_generation=max_gen)
    line_png_bytes = _fig_to_png_bytes(fig_line)

    with col_timeline:
        st.image(line_png_bytes, use_container_width=True)
        st.download_button(
            label=f"Download Timeline Graph ({max_gen} gen PNG)",
            data=line_png_bytes,
            file_name=f"genotype_proportions_line_{max_gen}.png",
            mime="image/png",
        )

    final_record = next(
        (row for row in reversed(history) if row["generation"] <= max_gen),
        history[-1],
    )
    with col_final:
        _render_final_frequencies(
            generation=int(final_record["generation"]),
            freq_aa_dom=float(final_record["freq_AA"]),
            freq_aa_het=float(final_record["freq_Aa"]),
            freq_aa_rec=float(final_record["freq_aa"]),
        )

    st.divider()

    # --- SECTION 3: Genotype Proportions at Time Points ---
    st.subheader("Genotype Proportions at Time Points")
    fig_pies = pie_plotter.build_figure(max_generation=max_gen, step=pie_step)
    pies_png_bytes = _fig_to_png_bytes(fig_pies)

    st.image(pies_png_bytes, use_container_width=True)

    dl_pies_col, dl_json_col = st.columns([1.0, 1.0])
    with dl_pies_col:
        st.download_button(
            label=f"Download All Pie Charts ({max_gen} gen PNG)",
            data=pies_png_bytes,
            file_name=f"genotype_proportions_pies_{max_gen}.png",
            mime="image/png",
        )

    export_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "initial_genotypes": {
            "category": genotypes.category,
            "p": round(genotypes.p, 2),
            "q": round(genotypes.q, 2),
            "AA": round(genotypes.AA, 2),
            "Aa": round(genotypes.Aa, 2),
            "aa": round(genotypes.aa, 2),
        },
        "selection_categories": {
            "AA": s_values.SAA_label,
            "Aa": s_values.SAa_label,
            "aa": s_values.Saa_label,
        },
        "generations_simulated": DEFAULT_GENERATIONS,
        "history": history,
    }
    with dl_json_col:
        st.download_button(
            label="Download Simulation Data (JSON)",
            data=json.dumps(export_payload, indent=2),
            file_name="selection_data.json",
            mime="application/json",
        )


if __name__ == "__main__":
    run_streamlit_app()