"""Matplotlib and Seaborn visualizations for placement analytics."""

from pathlib import Path
from typing import Callable
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns

from backend.analyzer import PlacementAnalyzer


sns.set_theme(style="whitegrid", palette="Set2")


class PlacementVisualizer:
    """Builds Matplotlib/Seaborn figures from a PlacementAnalyzer instance."""

    def __init__(self, analyzer: PlacementAnalyzer) -> None:
        self.analyzer = analyzer

    @staticmethod
    def _empty_figure(title: str, message: str = "No data available for current filters.") -> Figure:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, color="#666666")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.axis("off")
        fig.tight_layout()
        return fig

    def plot_department_placement(self) -> Figure:
        dept_df = self.analyzer.department_analysis()
        if dept_df.empty:
            return self._empty_figure("Department-wise Placement Percentage")

        fig, ax = plt.subplots(figsize=(8.5, 5))
        bars = sns.barplot(
            data=dept_df,
            x="Department",
            y="Placement_Percentage",
            hue="Department",
            palette="viridis",
            legend=False,
            ax=ax,
        )
        for container in bars.containers:
            ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 110)
        ax.set_title("Department-wise Placement Percentage", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Department", fontsize=11)
        ax.set_ylabel("Placement Percentage (%)", fontsize=11)
        fig.tight_layout()
        return fig

    def plot_placement_pie(self) -> Figure:
        summary = self.analyzer.overall_summary()
        placed = summary["placed_students"]
        unplaced = summary["unplaced_students"]
        if placed + unplaced == 0:
            return self._empty_figure("Overall Placement Status")

        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.pie(
            [placed, unplaced],
            labels=[f"Placed ({placed})", f"Unplaced ({unplaced})"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#2e8b57", "#d9534f"],
            wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 11, "fontweight": "bold"},
        )
        ax.set_title("Overall Placement Status Distribution", fontsize=14, fontweight="bold", pad=12)
        fig.tight_layout()
        return fig

    def plot_salary_distribution(self) -> Figure:
        placed_df = self.analyzer.placed_students()
        if placed_df.empty:
            return self._empty_figure("Salary Package Distribution (Placed Students Only)")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

        sns.histplot(placed_df["Package_LPA"], bins=15, kde=True, color="#1f77b4", ax=axes[0])
        mean_pkg = placed_df["Package_LPA"].mean()
        axes[0].axvline(mean_pkg, color="#d62728", linestyle="--", linewidth=2, label=f"Mean: {mean_pkg:.2f} LPA")
        axes[0].set_title("Salary Package Histogram (Placed Only)", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Package (LPA)")
        axes[0].set_ylabel("Number of Students")
        axes[0].legend()

        sns.boxplot(
            data=placed_df,
            x="Department",
            y="Package_LPA",
            hue="Department",
            palette="Set2",
            legend=False,
            ax=axes[1],
        )
        axes[1].set_title("Salary Package by Department (Placed Only)", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Department")
        axes[1].set_ylabel("Package (LPA)")

        fig.tight_layout()
        return fig

    def plot_cgpa_vs_placement(self) -> Figure:
        cgpa_df = self.analyzer.cgpa_analysis()
        cgpa_df = cgpa_df[cgpa_df["Total_Students"] > 0]
        if cgpa_df.empty:
            return self._empty_figure("CGPA Category vs Placement Percentage")

        fig, ax = plt.subplots(figsize=(8.5, 5))
        bars = sns.barplot(
            data=cgpa_df,
            x="CGPA_Category",
            y="Placement_Percentage",
            hue="CGPA_Category",
            palette="Blues_d",
            legend=False,
            ax=ax,
        )
        for container in bars.containers:
            ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.set_title("CGPA Category vs Placement Percentage", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("CGPA Category", fontsize=11)
        ax.set_ylabel("Placement Percentage (%)", fontsize=11)
        fig.tight_layout()
        return fig

    def plot_skills_analysis(self, top_n: int = 10) -> Figure:
        skills_df = self.analyzer.skills_analysis().head(top_n)
        if skills_df.empty:
            return self._empty_figure("Technical Skills Analysis")

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        sns.barplot(
            data=skills_df,
            y="Skill",
            x="Placed_Students",
            hue="Skill",
            palette="crest",
            legend=False,
            ax=axes[0],
        )
        for container in axes[0].containers:
            axes[0].bar_label(container, padding=3, fontsize=9)
        axes[0].set_title(f"Top {len(skills_df)} Skills Among Placed Students", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Placed Student Count")
        axes[0].set_ylabel("Technical Skill")

        rate_sorted = skills_df.sort_values("Placement_Rate", ascending=False)
        sns.barplot(
            data=rate_sorted,
            y="Skill",
            x="Placement_Rate",
            hue="Skill",
            palette="mako",
            legend=False,
            ax=axes[1],
        )
        for container in axes[1].containers:
            axes[1].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
        axes[1].set_xlim(0, 112)
        axes[1].set_title("Placement Success Rate by Skill", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Placement Rate (%)")
        axes[1].set_ylabel("")

        fig.tight_layout()
        return fig

    def plot_internship_vs_placement(self) -> Figure:
        intern_df = self.analyzer.internship_analysis()
        if intern_df.empty:
            return self._empty_figure("Internship vs Placement Percentage")

        fig, ax = plt.subplots(figsize=(7, 4.8))
        bars = sns.barplot(
            data=intern_df,
            x="Internship",
            y="Placement_Percentage",
            hue="Internship",
            palette={"Yes": "#2e8b57", "No": "#e67e22"},
            legend=False,
            ax=ax,
        )
        for container in bars.containers:
            ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 112)
        ax.set_title("Internship Completion vs Placement Percentage", fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Internship Completed", fontsize=11)
        ax.set_ylabel("Placement Percentage (%)", fontsize=11)
        fig.tight_layout()
        return fig

    def plot_company_summary(self, top_n: int = 10) -> Figure:
        comp_df = self.analyzer.company_analysis().head(top_n)
        if comp_df.empty:
            return self._empty_figure("Company-wise Recruitment Summary")

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        sns.barplot(
            data=comp_df,
            y="Company",
            x="Students_Hired",
            hue="Company",
            palette="rocket",
            legend=False,
            ax=axes[0],
        )
        for container in axes[0].containers:
            axes[0].bar_label(container, padding=3, fontsize=9)
        axes[0].set_title(f"Top {len(comp_df)} Recruiting Companies (Hires)", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Students Hired")
        axes[0].set_ylabel("Company")

        pkg_sorted = comp_df.sort_values("Avg_Package_LPA", ascending=False)
        sns.barplot(
            data=pkg_sorted,
            y="Company",
            x="Avg_Package_LPA",
            hue="Company",
            palette="flare",
            legend=False,
            ax=axes[1],
        )
        for container in axes[1].containers:
            axes[1].bar_label(container, fmt="%.2f", padding=3, fontsize=9)
        axes[1].set_title("Average Package Offered by Company (LPA)", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Average Package (LPA)")
        axes[1].set_ylabel("")

        fig.tight_layout()
        return fig

    def plot_batch_trend(self) -> Figure:
        batch_df = self.analyzer.batch_analysis()
        if batch_df.empty:
            return self._empty_figure("Batch-wise Placement Trend")

        fig, ax1 = plt.subplots(figsize=(8.5, 5))
        x_labels = batch_df["Batch"].astype(str)

        bars = ax1.bar(
            x_labels,
            batch_df["Placement_Percentage"],
            color="#4c72b0",
            alpha=0.85,
            width=0.5,
            label="Placement %",
        )
        ax1.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=10, fontweight="bold")
        ax1.set_ylim(0, 112)
        ax1.set_xlabel("Graduation Batch", fontsize=11)
        ax1.set_ylabel("Placement Percentage (%)", color="#4c72b0", fontsize=11)

        ax2 = ax1.twinx()
        ax2.plot(
            x_labels,
            batch_df["Avg_Package_LPA"],
            color="#dd8452",
            marker="o",
            linewidth=2.5,
            markersize=8,
            label="Avg Package (LPA)",
        )
        ax2.set_ylabel("Average Package (LPA)", color="#dd8452", fontsize=11)
        ax2.set_ylim(0, max(12.0, float(batch_df["Avg_Package_LPA"].max()) * 1.35))
        ax2.grid(False)

        ax1.set_title("Batch-wise Placement Percentage & Average Package", fontsize=13, fontweight="bold", pad=12)
        fig.tight_layout()
        return fig

    def plot_correlation_heatmap(self) -> Figure:
        corr = self.analyzer.correlation_matrix()
        dept_batch = self.analyzer.department_batch_heatmap_data()
        if corr.empty:
            return self._empty_figure("Correlation & Department-Batch Heatmaps")

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            ax=axes[0],
        )
        axes[0].set_title("Feature Correlation Heatmap", fontsize=12, fontweight="bold")

        if not dept_batch.empty:
            sns.heatmap(
                dept_batch,
                annot=True,
                fmt=".1f",
                cmap="YlGnBu",
                vmin=0,
                vmax=100,
                ax=axes[1],
            )
            axes[1].set_title("Placement % by Department & Batch", fontsize=12, fontweight="bold")
        else:
            axes[1].axis("off")

        fig.tight_layout()
        return fig

    def save_all_charts(self, output_dir: str | Path) -> list[Path]:
        """Generate and save all analytical charts to output_dir."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        chart_specs: list[tuple[str, Callable[[], Figure]]] = [
            ("01_department_placement.png", self.plot_department_placement),
            ("02_placement_status_pie.png", self.plot_placement_pie),
            ("03_salary_distribution.png", self.plot_salary_distribution),
            ("04_cgpa_vs_placement.png", self.plot_cgpa_vs_placement),
            ("05_technical_skills.png", self.plot_skills_analysis),
            ("06_internship_vs_placement.png", self.plot_internship_vs_placement),
            ("07_company_hiring.png", self.plot_company_summary),
            ("08_batch_placement_trend.png", self.plot_batch_trend),
            ("09_correlation_heatmaps.png", self.plot_correlation_heatmap),
        ]

        saved_paths: list[Path] = []
        for filename, plot_fn in chart_specs:
            fig = plot_fn()
            target = out / filename
            fig.savefig(target, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved_paths.append(target)
        return saved_paths
