-- Build one lead credible set per non-GWAS study and select colocalised non-sQTL eQTL and plasma pQTL rows.
-- Placeholders replaced in src/pairing.py: __CS_GLOB__, __STUDY_GLOB__, __COLOC_GLOB__, __H4_MIN__, __CLPP_MIN__
WITH cs_ranked AS (
    SELECT
        cs.id AS cs_id,
        cs.studyId,
        ROW_NUMBER() OVER (
            PARTITION BY cs.studyId
            ORDER BY cs.logBayesFactor DESC NULLS LAST, cs.id ASC
        ) AS rn
    FROM read_parquet('__CS_GLOB__') cs
    INNER JOIN read_parquet('__STUDY_GLOB__') s ON s.studyId = cs.studyId
    WHERE s.studyType <> 'gwas'
),
lead_cs AS (
    SELECT studyId, cs_id AS leadLocusId FROM cs_ranked WHERE rn = 1
)
SELECT
    c.leftLocusId,
    lc.studyId,
    lc.leadLocusId,
    s.projectId,
    s.biosampleId,
    s.traitFromSource,
    s.geneId,
    c.rightStudyType,
    c.h4,
    c.clpp,
    c.betaRatioSignAverage AS r
FROM read_parquet('__COLOC_GLOB__') c
INNER JOIN lead_cs lc ON c.rightLocusId = lc.leadLocusId
INNER JOIN read_parquet('__STUDY_GLOB__') s
    ON lc.studyId = s.studyId AND s.studyType = c.rightStudyType
WHERE c.rightStudyType IN ('eqtl', 'pqtl')
  AND c.h4 >= __H4_MIN__
  AND c.clpp >= __CLPP_MIN__
  AND c.betaRatioSignAverage IS NOT NULL
