# R packages used by analysis/ (results produced with R 4.5.3, lme4 2.0.1, lmerTest 3.2.1, segmented 2.2.1).
needed <- c("tidyverse", "readxl", "lme4", "lmerTest", "segmented", "ggrepel", "patchwork", "scales",
            "writexl")                                    # writexl: pipeline/ only
missing <- needed[!needed %in% rownames(installed.packages())]
if (length(missing)) install.packages(missing, repos = "https://cloud.r-project.org")
