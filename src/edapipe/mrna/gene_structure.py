"""Gene-level structure: variability, stability, and co-expression modules.

Three related questions about the genes rather than the samples.

**Which genes vary?** Highly variable gene selection, which is what every downstream
embedding and clustering step is built on. See :mod:`edapipe.mrna.hvg`.

**Do the genes that shouldn't vary, not vary?** Housekeeping genes are the negative
control. They are expected to be stably expressed regardless of condition, so if
their coefficient of variation is comparable to the rest of the transcriptome, the
normalisation has not worked -- and nothing downstream should be believed.

**Which genes vary together?** Co-expression modules. Groups of genes moving in
concert usually share a regulatory programme, and summarising each module by its
eigengene (the module's first principal component) turns thousands of gene columns
into a handful of interpretable scores that can be correlated against sample traits.

Note the deliberate divergence from the generic pipeline: modules use a **signed**
distance by default. For redundancy analysis ``r = -0.95`` means "same information",
but a gene and its repressor are distinct biological entities and should not be
merged into one module.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from edapipe.core.analyzer import BaseAnalyzer, RunContext
from edapipe.core.dataset import Dataset
from edapipe.core.result import AnalysisResult
from edapipe.mrna.expression import ExpressionMatrix
from edapipe.mrna.hvg import select_hvg
from edapipe.plotting import mrna_plots
from edapipe.stats.clustering import cluster_features
from edapipe.stats.corr_blocked import compute_correlation
from edapipe.stats.moments import coefficient_of_variation
from edapipe.stats.multiple_testing import benjamini_hochberg

__all__ = ["GeneStructureAnalyzer", "module_eigengenes"]

logger = logging.getLogger(__name__)


def module_eigengenes(expression: pd.DataFrame, labels: np.ndarray, genes: list[str]) -> pd.DataFrame:
    """Summarise each co-expression module by its first principal component.

    The eigengene is the single series that best represents a module's shared
    behaviour across samples. Its sign is arbitrary out of the SVD, so it is oriented
    to correlate positively with the module's mean expression -- otherwise a module's
    trait correlation could flip sign between runs for no reason.

    Parameters
    ----------
    expression:
        Samples x genes, normalised.
    labels:
        Module id per gene, aligned with ``genes``.
    genes:
        Gene names in the same order as ``labels``.

    Returns
    -------
    pandas.DataFrame
        Samples x modules, each column standardised.
    """
    from sklearn.decomposition import PCA

    eigengenes: dict[str, np.ndarray] = {}
    for module_id in np.unique(labels):
        members = [genes[i] for i in np.flatnonzero(labels == module_id)]
        if len(members) < 2:
            continue
        block = expression[members].to_numpy(dtype=np.float64)
        block = np.where(np.isfinite(block), block, 0.0)

        component = PCA(n_components=1, random_state=0).fit_transform(
            block - block.mean(axis=0, keepdims=True)
        )[:, 0]

        # Orient by the module mean so the sign is reproducible and interpretable.
        module_mean = block.mean(axis=1)
        if np.corrcoef(component, module_mean)[0, 1] < 0:
            component = -component

        spread = component.std()
        eigengenes[f"module_{int(module_id)}"] = component / spread if spread > 0 else component

    return pd.DataFrame(eigengenes, index=expression.index)


class GeneStructureAnalyzer(BaseAnalyzer):
    """Highly variable genes, housekeeping stability, and co-expression modules."""

    name = "mrna_gene_structure"
    title = "Gene-level structure"
    description = (
        "Which genes carry the variation in this cohort, whether the genes expected "
        "to be stable actually are, and which genes move together. Co-expression "
        "modules use a signed distance, so a gene and its repressor stay in separate "
        "modules rather than being merged as 'redundant'."
    )

    def analyse(self, dataset: Dataset, ctx: RunContext) -> AnalysisResult:
        result = self.new_result()
        matrix: ExpressionMatrix | None = ctx.get("expression_matrix")
        normalised: pd.DataFrame | None = ctx.get("normalised")
        if matrix is None or normalised is None:
            result.add_finding("critical", "normalised expression was not available to this step")
            return result

        cfg = ctx.config.mrna
        hvg_genes, hvg_table = select_hvg(
            normalised.to_numpy(dtype=np.float64),
            normalised.columns,
            n_top=cfg.n_hvg,
            method=cfg.hvg_method,
        )
        result.note(
            f"highly variable genes were selected by the "
            f"{cfg.hvg_method.replace('_', ' ')} method, which controls for the fact "
            f"that expression variance scales with expression level -- ranking genes "
            f"by raw variance would simply return the most highly expressed ones"
        )

        housekeeping = self._housekeeping_check(result, matrix, normalised, hvg_table, cfg)
        modules = self._coexpression_modules(result, normalised, hvg_genes, cfg, ctx)

        result.summary = {
            "Genes analysed": f"{normalised.shape[1]:,}",
            "Highly variable": f"{len(hvg_genes):,}",
            "Housekeeping found": f"{len(housekeeping):,}" if housekeeping is not None else "0",
            "Co-expression modules": f"{modules['n_modules']:,}" if modules else "n/a",
            "Genes in modules": f"{modules['n_assigned']:,}" if modules else "n/a",
        }

        self._add_hvg_table(result, hvg_table, cfg)
        result.artifacts["hvg_genes"] = hvg_genes
        result.artifacts["hvg_table"] = hvg_table
        if modules:
            result.artifacts["modules"] = modules["clusters"]
            result.artifacts["eigengenes"] = modules["eigengenes"]

        self._add_figures(result, hvg_table, modules, housekeeping, normalised, ctx)
        return result

    # -- Housekeeping ---------------------------------------------------------

    def _housekeeping_check(
        self,
        result: AnalysisResult,
        matrix: ExpressionMatrix,
        normalised: pd.DataFrame,
        hvg_table: pd.DataFrame,
        cfg,
    ) -> pd.DataFrame | None:
        """Check that housekeeping genes are, in fact, stably expressed.

        This is the closest thing to a positive control the data affords. Housekeeping
        genes should sit at the low end of the cohort's variability distribution; if
        they do not, the normalisation is suspect and every downstream comparison
        inherits that.
        """
        panel = (
            [g for g in cfg.housekeeping_genes if g in normalised.columns]
            if cfg.housekeeping_genes
            else matrix.housekeeping_present()
        )
        panel = [g for g in panel if g in normalised.columns]
        if len(panel) < 3:
            result.note(
                "fewer than three housekeeping genes from the reference panel were "
                "found in this matrix (gene identifiers may be Ensembl IDs rather "
                "than HGNC symbols), so the stability check was skipped"
            )
            return None

        values = normalised[panel].to_numpy(dtype=np.float64)
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0, ddof=1)
        cv = coefficient_of_variation(mean, std)

        all_mean = np.nanmean(normalised.to_numpy(dtype=np.float64), axis=0)
        all_std = np.nanstd(normalised.to_numpy(dtype=np.float64), axis=0, ddof=1)
        all_cv = coefficient_of_variation(all_mean, all_std)
        median_all_cv = float(np.nanmedian(all_cv))

        table = pd.DataFrame(
            {
                "mean expression": mean,
                "std": std,
                "CV": cv,
                "CV vs cohort median": cv / median_all_cv if median_all_cv > 0 else np.nan,
                "flagged as variable": hvg_table["hvg"].reindex(panel).to_numpy(),
            },
            index=panel,
        )
        table.index.name = "gene"
        result.add_table(
            "housekeeping",
            table.sort_values("CV", ascending=False),
            f"Housekeeping genes, most variable first. These are expected to be "
            f"stable, so a coefficient of variation well above the cohort median "
            f"({median_all_cv:.3f}) points to a normalisation or RNA-quality problem "
            f"rather than biology.",
            max_rows=40,
            highlight="CV",
        )

        unstable = table[table["CV vs cohort median"] > 1.0]
        if len(unstable) > 0.3 * len(table):
            result.add_finding(
                "serious",
                f"{len(unstable)} of {len(table)} housekeeping genes are more variable "
                f"than the median gene in this cohort; the normalisation has probably "
                f"not removed technical variation, and downstream comparisons are "
                f"unreliable until that is resolved",
            )
        else:
            result.add_finding(
                "info",
                f"housekeeping genes are stable relative to the transcriptome "
                f"({len(table) - len(unstable)} of {len(table)} below the cohort "
                f"median CV), consistent with adequate normalisation",
            )
        return table

    # -- Modules --------------------------------------------------------------

    def _coexpression_modules(
        self, result: AnalysisResult, normalised: pd.DataFrame, hvg_genes: list[str], cfg, ctx: RunContext
    ) -> dict | None:
        """Cluster the variable genes into co-expression modules."""
        genes = hvg_genes or list(normalised.columns)
        cap = ctx.config.correlation.max_features_linkage
        if len(genes) > cap:
            variance = normalised[genes].var(axis=0).sort_values(ascending=False)
            genes = [str(g) for g in normalised.columns if g in set(variance.index[:cap])]
            result.note(
                f"module detection used the {len(genes):,} most variable genes; "
                f"hierarchical clustering needs a dense gene-by-gene distance matrix "
                f"and runs superlinearly (correlation.max_features_linkage)"
            )
        if len(genes) < 10:
            result.note("too few genes to detect co-expression modules")
            return None

        block = normalised[genes].to_numpy(dtype=np.float32)
        outcome = compute_correlation(
            genes,
            block,
            method="pearson",
            max_features_dense=cap,
            threshold=0.0,
            memory_budget=ctx.memory_budget,
        )
        if outcome.matrix is None:
            result.note("the gene correlation matrix could not be materialised, so modules were skipped")
            return None

        clusters = cluster_features(
            genes,
            outcome.matrix,
            metric=cfg.module_distance,
            method=ctx.config.correlation.linkage_method,
            threshold=ctx.config.correlation.cluster_threshold,
            auto_threshold=ctx.config.correlation.silhouette_sweep,
        )
        for note in clusters.notes:
            result.note(note)
        result.note(
            "modules use a signed correlation distance: unlike the generic feature "
            "grouping, a gene and its repressor are biologically distinct and are "
            "kept in different modules"
        )

        # Small clusters are mostly noise; merging them into one bucket keeps the
        # module table readable and the trait tests few enough to correct honestly.
        sizes = clusters.sizes()
        kept = {cid for cid, size in sizes.items() if size >= cfg.min_module_size}
        n_assigned = sum(sizes[cid] for cid in kept)
        if not kept:
            result.add_finding(
                "info",
                f"no co-expression module reached the minimum size of "
                f"{cfg.min_module_size} genes; the variable genes do not form "
                f"coherent groups in this cohort",
            )
            return None

        mask = np.isin(clusters.labels, list(kept))
        eigengenes = module_eigengenes(
            normalised,
            clusters.labels[mask],
            [genes[i] for i in np.flatnonzero(mask)],
        )

        rows = [
            {
                "module": f"module_{cid}",
                "genes": sizes[cid],
                "representative": clusters.representatives.get(cid, ""),
                "members": ", ".join(clusters.members(cid)[:5])
                + (" …" if sizes[cid] > 5 else ""),
            }
            for cid in sorted(kept, key=lambda c: -sizes[c])
        ]
        result.add_table(
            "modules",
            pd.DataFrame(rows).set_index("module"),
            f"Co-expression modules with at least {cfg.min_module_size} genes. Genes "
            f"in a module move together across samples and often share a regulatory "
            f"programme.",
            max_rows=30,
            highlight="genes",
        )

        self._module_traits(result, eigengenes, normalised, cfg, ctx)

        result.add_finding(
            "info",
            f"{len(kept)} co-expression module(s) covering {n_assigned:,} genes were "
            f"detected; each is summarised by its eigengene, the module's first "
            f"principal component",
        )
        return {
            "clusters": clusters,
            "eigengenes": eigengenes,
            "n_modules": len(kept),
            "n_assigned": n_assigned,
            "kept": kept,
        }

    def _module_traits(
        self, result: AnalysisResult, eigengenes: pd.DataFrame, normalised: pd.DataFrame, cfg, ctx
    ) -> None:
        """Correlate module eigengenes against sample metadata."""
        matrix: ExpressionMatrix = ctx.require("expression_matrix")
        metadata = matrix.metadata
        if metadata is None or metadata.empty or eigengenes.empty:
            return

        from edapipe.stats.linear import associate_scores_with_covariates

        table = associate_scores_with_covariates(
            eigengenes.to_numpy(dtype=np.float64),
            list(eigengenes.columns),
            metadata,
        )
        if table.empty:
            return
        table["q"] = benjamini_hochberg(table["p"].to_numpy())

        significant = table[table["q"] < cfg.covariate_fdr_alpha].sort_values("q")
        if significant.empty:
            result.add_finding(
                "info", "no co-expression module is associated with any sample covariate"
            )
            return

        result.add_table(
            "module_traits",
            significant.set_index("score").drop(columns=["p"]),
            f"Co-expression modules associated with sample metadata "
            f"(BH-adjusted q < {cfg.covariate_fdr_alpha} across all "
            f"{len(table)} module-by-covariate tests).",
            max_rows=30,
        )
        result.add_finding(
            "info",
            f"{significant['score'].nunique()} module(s) are associated with sample "
            f"covariates, which is the most direct link between the gene groups and "
            f"the experimental design",
        )

    # -- Output ---------------------------------------------------------------

    def _add_hvg_table(self, result: AnalysisResult, hvg_table: pd.DataFrame, cfg) -> None:
        """Add the top highly variable genes."""
        criterion = (
            "standardised_variance" if cfg.hvg_method == "variance_stabilizing" else "normalised_dispersion"
        )
        top = hvg_table.sort_values(criterion, ascending=False).head(30)
        result.add_table(
            "highly_variable_genes",
            top.drop(columns=["bin"], errors="ignore"),
            "The most variable genes after correcting for expression level. These "
            "drive the principal components, the clustering, and the embedding.",
            max_rows=30,
            highlight=criterion,
        )

    def _add_figures(
        self,
        result: AnalysisResult,
        hvg_table: pd.DataFrame,
        modules: dict | None,
        housekeeping: pd.DataFrame | None,
        normalised: pd.DataFrame,
        ctx: RunContext,
    ) -> None:
        """Attach the gene-structure figures."""
        if not ctx.config.plotting.enabled:
            return
        cfg = ctx.config.plotting

        result.add_figure(
            "hvg_selection",
            mrna_plots.plot_hvg(hvg_table, cfg, method=ctx.config.mrna.hvg_method),
            "Gene variability against mean expression, with the selected highly "
            "variable genes highlighted. Selection corrects for expression level, "
            "which is why the highlighted points are not simply the rightmost ones.",
        )
        if housekeeping is not None:
            result.add_figure(
                "housekeeping_cv",
                mrna_plots.plot_housekeeping(housekeeping, normalised, cfg),
                "Coefficient of variation of housekeeping genes against the "
                "distribution for all genes. They should sit in the left tail; if "
                "they do not, normalisation has not removed the technical variation.",
            )
        if modules:
            result.add_figure(
                "module_sizes",
                mrna_plots.plot_module_sizes(modules, cfg),
                "Number of genes in each co-expression module.",
            )
            result.add_figure(
                "module_eigengenes",
                mrna_plots.plot_eigengene_heatmap(modules["eigengenes"], cfg),
                "Module eigengenes across samples. Each row is a module summarised to "
                "one value per sample; blocks of samples sharing a pattern are the "
                "cohort's biological structure.",
            )
