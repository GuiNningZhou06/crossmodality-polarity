-- Pair non-sQTL eQTL (by molecular class) with plasma pQTL on the same GWAS lead credible-set anchor
-- and gene, taking at most one best-QTL-credible-set row per (GWAS anchor, gene, QTL study) and one per pQTL.
-- Placeholders: __BASE_TABLE__, __BIOSAMPLE__
WITH qtl_ranked AS (
    SELECT
        leftLocusId, geneId, studyId, projectId, biosampleId, traitFromSource, mol_class,
        h4, clpp, r, leadLocusId,
        ROW_NUMBER() OVER (
            PARTITION BY leftLocusId, geneId, studyId
            ORDER BY clpp DESC, h4 DESC, studyId ASC
        ) AS rn
    FROM __BASE_TABLE__
    WHERE rightStudyType = 'eqtl'
),
pqtl_ranked AS (
    SELECT
        leftLocusId, geneId,
        studyId AS pqtl_studyId,
        projectId AS pqtl_projectId,
        h4 AS pqtl_h4,
        clpp AS pqtl_clpp,
        r AS pqtl_r,
        ROW_NUMBER() OVER (
            PARTITION BY leftLocusId, geneId
            ORDER BY clpp DESC, h4 DESC, studyId ASC
        ) AS rn
    FROM __BASE_TABLE__
    WHERE rightStudyType = 'pqtl'
      AND biosampleId = '__BIOSAMPLE__'
)
SELECT
    q.leftLocusId, q.geneId, q.studyId, q.projectId, q.biosampleId, q.traitFromSource, q.mol_class,
    q.h4, q.clpp, q.r AS qtl_r, q.leadLocusId,
    p.pqtl_studyId, p.pqtl_projectId, p.pqtl_h4, p.pqtl_clpp, p.pqtl_r,
    CASE WHEN q.r * p.pqtl_r < 0 THEN 1 ELSE 0 END AS is_opp
FROM qtl_ranked q
INNER JOIN pqtl_ranked p
    ON q.leftLocusId = p.leftLocusId
   AND q.geneId = p.geneId
WHERE q.rn = 1 AND p.rn = 1
ORDER BY q.mol_class, q.studyId, q.leftLocusId
