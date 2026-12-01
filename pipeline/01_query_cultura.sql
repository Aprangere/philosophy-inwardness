-- 01_query_cultura.sql
-- The individuals the study starts from (philosophers, scholars, theologians, polymaths, muhaddiths, metaphysicians) with
-- name, impact year, occupations, gender and region, from the Cultura database (de Dampierre et al.).
-- Result: data/database/cultura_query.csv (86,875 individuals).
-- The query reads the tables "consolidate" and "individuals_regions" of the build of the database used at the time. The public
-- file cultura_03_2025.db (https://doi.org/10.17605/OSF.IO/2EUXR) is a later build with other table names, so the query does
-- not run on it as it stands.

SELECT DISTINCT
    c."wikidata_id",
    c."name_en",
    c."impact_year",
    c."occupations",
    c."gender",
    reg."iso_country_name" AS "country",
    reg."origins" AS "country_name_source",
    reg."region",
    reg."macro_region"
FROM "consolidate" c
LEFT JOIN "individuals_regions" reg
    ON c."wikidata_id" = reg."wikidata_id"
WHERE c."name_en" IS NOT NULL
  AND (
       c."occupations" LIKE '%philosopher%'
    OR c."occupations" LIKE '%scholar%'
    OR c."occupations" LIKE '%theologian%'
    OR c."occupations" LIKE '%polymath%'
    OR c."occupations" LIKE '%muhaddith%'
    OR c."occupations" LIKE '%metaphysician%'
  );
