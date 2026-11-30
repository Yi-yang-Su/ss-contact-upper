# 拆分附图图注草稿（02D）

共 20 张。下列 S 号仅指现行 PDF 的父图位置；拆分后的新 S 编号尚未指定。括号外英文段落为可插入图注，核对记录为编辑信息。

## USSeedDepth1

当前位置：父图 Figure S2，Section 1；Current PDF page 7 caption; source Markdown figure order。

Inference-seed dispersion in the historical original-200 post-cutoff panel and its matched pre-cutoff subset of up to 198 domains, with metric-defined finite support of 190–200 H groups. (A–D) Mean within-target standard deviations across the three registered inference seeds are shown for Q3 exact agreement, Q8 exact agreement, all-range contact MCC and long-range contact MCC. Single-sequence and MSA AF2 recycle/template conditions are shown separately for the post and matched-pre cohorts. The plotted quantity is seed dispersion, not a confidence interval for accuracy. Sources: `figures/publication/US03_values.tsv`.

核对记录：原200 post及matched pre198；64 saved rows; endpoint-specific finite H 190–200; three inference seeds。绘制筛选：`All source rows; endpoint/condition/cohort are distinct`。

## USSeedDepth2_v2

当前位置：父图 Figure S2，Section 2；Current PDF page 7 caption; source Markdown figure order。

Saved target means from the historical small-complete MSA-depth experiment, with finite support varying from 80 to 100 targets across endpoints and depth conditions. (A–C) Q3, Q5 and Q8 exact agreement. (D–F) Contact information score Qinf, contact MCC and contact precision among the top-L predictions. Each tick gives the depth condition followed by its finite denominator; Full uses the complete source alignment rather than a fixed depth. Error bars are the saved marginal 95% intervals. This historical panel is separate from the current 408-domain local-MSA experiment. Sources: `figures/publication/USSeedDepth2_v2_values.tsv`, `figures/publication/USX184_values.tsv`.

核对记录：历史small_complete MSA depth sweep；Six depths × six endpoints; finite n varies per depth and metric (80–100)。绘制筛选：`All 36 rows`。

## USFilterSupport1

当前位置：父图 Figure S3，Section 1；Current PDF page 8 caption; source Markdown figure order。

Confidence filtering in the historical original-200 panel compares four-recycle single-sequence AF2 with four-recycle ESMFold. (A) Q5 exact agreement. (B) H groups with finite Q5 exact scores. (C) Retained residues. (D) H groups with finite Q5 information scores. Support depends on model, threshold and endpoint; Qinf can be undefined when exact agreement remains defined. Lines and saved uncertainty bands describe threshold-specific means and changing support, rather than a fixed cohort. Sources: `figures/publication/USX225_values.tsv`, `figures/publication/USX226_values.tsv`, `figures/publication/USX227_values.tsv`.

核对记录：原200域独立single/ESMFold cutoff panel；Per-cutoff finite H and retained residues; Q5 exact and Qinf supports differ。绘制筛选：`r4, q5_exact; Qinf finite support as plotted`。

## USFilterSupport2

当前位置：父图 Figure S3，Section 2；Current PDF page 8 caption; source Markdown figure order。

Confidence-threshold estimates in the historical original-200 post-cutoff panel retain the metric- and threshold-defined H denominators of each AF2 arm. (A–C) Single-sequence Q3, Q5 and Q8 exact agreement. (D–F) The corresponding MSA estimates. Colour distinguishes the source pointwise intervals from simultaneous intervals over the registered threshold grid within each condition; it does not distinguish additional models. Separate native supports are retained and are not relabelled as CATH408. Sources: `figures/publication/USX91_values.tsv`, `figures/publication/USX92_values.tsv`, `figures/publication/USX93_values.tsv`.

核对记录：原200域single/MSA confidence grid；Endpoint/condition/pLDDT-specific n_families_metric; not 408。绘制筛选：`model_condition; single_r4,msa_r4; exact Q3/Q5/Q8`。

## USReferenceSearch1

当前位置：父图 Figure S4，Section 1；Current PDF page 11 caption; source Markdown figure order。

Reference-selection sensitivity in the historical CATH family panel uses matched finite families for each contrast, alignment and endpoint; effective denominators are retained in the corresponding source rows. (A) Differences in Q5 exact agreement relative to the H-level reference choice. (B) Differences in all-contact AP. (C) Fractions with changed reference identities. T, A, C and H denote the CATH topology, architecture, class and homologous-superfamily levels. Needleman–Wunsch (NW), Smith–Waterman (SW), structure-refined proxy and US-align mappings are compared under the no-identity-filter policy. Error bars retain the registered paired intervals for each contrast. Sources: `figures/publication/USX101_values.tsv`, `figures/publication/USX102_values.tsv`, `figures/publication/USX103_values.tsv`, `figures/publication/USX104_values.tsv`, `figures/publication/USX105_values.tsv`, `figures/publication/USX109_values.tsv`.

核对记录：历史CATH reference-selection panel；Matched families depend on T−H/A−H/C−H and alignment; selected no-identity-filter counts in evidence。绘制筛选：`identity_policy=all; Q5 exact/all-contact AP; T/A/C_minus_H`。

## USReferenceSearch2_v2

当前位置：父图 Figure S4，Section 2；Current PDF page 11 caption; source Markdown figure order。

Strict identity ceilings in the historical CATH S35-150 panel retain 42, 121, 129 and 131 represented families below 30%, 50%, 70% and 90% identity, respectively. (A) Exact Q3 agreement and the saved legacy segment score. (B) Contact F1 and MCC. Needleman–Wunsch mapping and each source endpoint's finite support are retained. The segment curve is a legacy score and is not relabelled SOV′99; identity bounds are exclusive upper ceilings. Sources: `figures/publication/USReferenceSearch2_v2_values.tsv`, `figures/publication/USX228_values.tsv`, `figures/publication/USX229_values.tsv`.

核对记录：历史CATH S35-150 strict-identity panel；42/121/129/131 represented families at <30/<50/<70/<90%。绘制筛选：`member contains s35_150_; needleman_wunsch`。

## USHistoricalSupport1

当前位置：父图 Figure S5，Section 1；Current PDF page 12 caption; source Markdown figure order。

Within-target reference-transfer differences in the 173-domain historical bridge use the source mask-specific finite observations. (A) ECDFs of target-informed minus sequence-selected transfer accuracy on original endpoint masks. (B) The corresponding differences on joint masks with the registered references. Q3, Q5 and Q8 are shown separately. The curves describe observed target distributions without confidence bands, and changes between panels reflect both masks and reference definitions. Sources: `figures/publication/USX9_values.tsv`.

核对记录：原200中历史173域桥接；173 family/target bridge; mask-specific position counts retained。绘制筛选：`Original source observations; figure plots within-target reference differences`。

## USHistoricalSupport2

当前位置：父图 Figure S5，Section 2；Current PDF page 12 caption; source Markdown figure order。

Model and reference scores in the historical 173-domain bridge retain separate model-common and joint-position masks. (A) Q5 exact agreement for four-recycle MSA AF2, the sequence-selected reference and the registered structural reference on joint positions. (B) Model-minus-reference Q3 differences for each reference arm. (C) MSA Q5 agreement under the model-common and joint masks. Saved means and intervals retain their paired positional support; changing masks is not a new independent cohort. Sources: `figures/publication/USX193_values.tsv`, `figures/publication/USX194_values.tsv`, `figures/publication/USX195_values.tsv`.

核对记录：历史173域共同位置桥接；173 H, with separate model-common and joint position masks。绘制筛选：`MSA r4, Q5 exact/common; Q3 model-reference differences`。

## USExcludedSupport1

当前位置：父图 Figure S6，Section 1；Current PDF page 13 caption; source Markdown figure order。

Coordinate support among the historical 27 domains excluded from the 173-domain bridge is evaluated separately from model prediction quality. (A) Fixed-position Cα-lDDT on the model-common mask, with 27 domains per arm. (B) The corresponding endpoint on three-way support, with 21 domains per arm. (C) Model-common versus three-way coordinate fractions for the 27 domains. Single-sequence AF2, MSA AF2 and ESMFold are compared under their saved four-recycle conditions; means and intervals retain the stated masks. Sources: `figures/publication/USX165_values.tsv`, `figures/publication/USX166_values.tsv`, `figures/publication/USX169_values.tsv`.

核对记录：原200中excluded27；27 model-common domains; 21 three-way endpoint domains; 27 coverage points。绘制筛选：`model endpoint, fixed_mask_lddt_ca, three r4 conditions`。

## USExcludedSupport2

当前位置：父图 Figure S6，Section 2；Current PDF page 13 caption; source Markdown figure order。

Included and excluded historical cohorts contain 173 and 27 domains for secondary-structure scores, respectively. (A) Four-recycle MSA AF2 exact Q3, Q5 and Q8 agreement. (B) Long-range contact AP at an 8 Å distance cutoff, with 172 included and 27 excluded finite domains. Dots and intervals are the saved cohort summaries. Cohort membership and endpoint-specific missingness are retained; the contact denominator does not equal the secondary-structure denominator. Sources: `figures/publication/USX170_values.tsv`, `figures/publication/USX171_values.tsv`, `figures/publication/USX172_values.tsv`, `figures/publication/USX173_values.tsv`.

核对记录：原200分included173/excluded27；SS 173/27; long AP 172/27; condition/metric-specific support。绘制筛选：`msa_r4; exact; AP cutoff8A`。

## USScopeTransfer1_v2

当前位置：父图 Figure S7，Section 1；Current PDF page 14 caption; source Markdown figure order。

SCOPe reference-to-query transfer compares the full eligible family set with a nested primary-200 subset. (A–C) Exact agreement, normalized information Qinf and contextual agreement Qseg for Q3, Q5 and Q8, with 1,371 finite families in the full set and 200 in the nested subset. (D) All-range and long-range contact MCC, with 1,370 and 1,360 full-set families, respectively, and 200 in each nested comparison. Points and bars show saved means and pointwise 95% intervals under Needleman–Wunsch mapping. The two cohorts overlap. Sources: `figures/publication/USScopeTransfer1_v2_values.tsv`, `figures/publication/USX89_values.tsv`.

核对记录：独立SCOPe历史集合及nested primary200；All: SS1371 H, all-MCC1370, long-MCC1360; nested200 all endpoints200。绘制筛选：`22 rows; two overlapping cohorts`。

## USScopeTransfer2

当前位置：父图 Figure S7，Section 2；Current PDF page 14 caption; source Markdown figure order。

SCOPe Q5 transfer under exclusive identity ceilings retains 1,371, 1,350, 1,170, 480 and 16 families at unrestricted, <50%, <40%, <30% and <20% identity, respectively. The left and right panels show Needleman–Wunsch query-to-reference and reference-to-query mapping. Points and intervals retain the direction-specific saved summaries. This is Section 2 of the current parent figure and displays the NW row only; the additional structure-refined-proxy row from the full component is omitted here, with full data retained in the source files. No third displayed section is implied. Sources: `figures/publication/USX28_values.tsv`, `figures/publication/USX29_values.tsv`.

核对记录：独立SCOPe历史全query集合；Both NW directions:1371/1350/1170/480/16 at all/<50/<40/<30/<20%。绘制筛选：`family,all_queries,q5_exact; only top row; Proxy cropped`。

## USAfdbTransfer1

当前位置：父图 Figure S8，Section 1；Current PDF page 15 caption; source Markdown figure order。

Long-range contact AP in the historical AFDB eligible set distinguishes filter-pass families from families with finite scores. (A) Query-to-reference mapping. (B) Reference-to-query mapping. The six inclusive lower identity thresholds retain 147/143/81/40/30/22 passing families; finite AP support is 144/140/78/37/27/20 in A and 142/138/77/38/28/20 in B. Each label reports passing/finite support. This cropped figure contains only A and B; MCC and coordinate-score panels from the full component, including lDDT, are omitted and remain available in the source data. Sources: `figures/publication/USX81_values.tsv`, `figures/publication/USX82_values.tsv`.

核对记录：历史AFDB147 eligible families；Pass counts147/143/81/40/30/22; finite AP q→r144/140/78/37/27/20; r→q142/138/77/38/28/20。绘制筛选：`At_Ah,NW,sequence_identity_min; only AP top row`。

## USAfdbTransfer2

当前位置：父图 Figure S8，Section 2；Current PDF page 15 caption; source Markdown figure order。

Historical AFDB Q5 agreement is evaluated at inclusive lower identity thresholds with separate support for each mapping procedure. (A) Needleman–Wunsch retains 147/143/81/40/30/22 families. (B) The structure-refined proxy retains 147/90/54/32/29/22 families at the same six thresholds. Labels give filter-pass/finite-score support; these counts coincide for this endpoint. Means and saved intervals describe each threshold-defined population, rather than a common fixed target set. Sources: `figures/publication/USX39_values.tsv`, `figures/publication/USX47_values.tsv`.

核对记录：历史AFDB147 eligible families；NW147/143/81/40/30/22; proxy147/90/54/32/29/22; finite=passing for Q5。绘制筛选：`At_Ah,q5_exact; six inclusive lower thresholds`。

## USPeriodControl1

当前位置：父图 Figure S9，Section 1；Current PDF page 16 caption; source Markdown figure order。

Historical matched pre/post comparisons use endpoint- and confidence-threshold-defined pairs from a roster of up to 198 domains. (A–C) Post-minus-pre differences in exact Q3, Q5 and Q8 agreement for four-recycle single-sequence AF2, MSA AF2 and ESMFold. Lines and saved confidence bands retain the paired support at each threshold. This historical roster is distinct from the current 401-pair temporal analysis. Sources: `figures/publication/USX94_values.tsv`, `figures/publication/USX95_values.tsv`, `figures/publication/USX96_values.tsv`.

核对记录：历史matched pre/post，最多198；Metric- and cutoff-defined paired H, up to198; not current401。绘制筛选：`single_r4,msa_r4,esmfold_r4; exact Q3/Q5/Q8`。

## USPeriodControl2

当前位置：父图 Figure S9，Section 2；Current PDF page 16 caption; source Markdown figure order。

Historical paired condition interactions use endpoint- and confidence-threshold-defined H pairs from the matched pre/post roster of up to 198 domains. (A–C) Changes between periods in the MSA-minus-single and ESMFold-minus-single exact-agreement contrasts for Q3, Q5 and Q8. Bands are the saved pointwise intervals for the interactions, not simultaneous intervals for the whole displayed grid. This figure is not the current 401-pair analysis. Sources: `figures/publication/USX97_values.tsv`, `figures/publication/USX98_values.tsv`, `figures/publication/USX99_values.tsv`.

核对记录：历史matched pre/post，最多198；Endpoint/cutoff-defined paired H; pointwise intervals, not full roster。绘制筛选：`msa_minus_single_r4,esmfold_minus_single_r4; exact Q3/Q5/Q8`。

## USPositionControl1_v2

当前位置：父图 Figure S10，Section 1；Current PDF page 17 caption; source Markdown figure order。

Nineteen synthetic count-matrix fixtures illustrate metric behaviour; these are constructed examples rather than biological H groups. (A) Exact agreement. (B) Multiclass MCC. (C) Qinf. Perfect, cyclically permuted, constant and independently randomized predictions are evaluated across the displayed alphabet sizes, together with empty, single-class and sparse-count cases. NA preserves undefined scores. In particular, normalized information can remain high under an incorrect state-label permutation. Sources: `figures/publication/USPositionControl1_v2_values.tsv`, `figures/publication/USX150_values.tsv`.

核对记录：构造计数夹具（非蛋白队列）；19 fixtures ×3 metrics; support is synthetic count-matrix N, not H。绘制筛选：`All57 rows; undefined scores retained`。

## USPositionControl2_v2

当前位置：父图 Figure S10，Section 2；Current PDF page 17 caption; source Markdown figure order。

Fixed-margin permutations test positional sensitivity in historical benchmark and experimental tracks, with 1,773 target/representation/seed units per track. (A) Counts of units whose Qseg, SOV′99 or Fuzzy scores vary when margins are held fixed. (B) ECDFs of the observed score range across 200 permutations in the CASP13 invited-target single-sequence AF2 panel, with 83 finite targets for each plotted metric. Count and distribution panels use different populations, and no confidence intervals are plotted. Sources: `figures/publication/USPositionControl2_v2_values.tsv`, `figures/publication/USX244_values.tsv`, `figures/publication/USX155_values.tsv`.

核对记录：历史benchmark/experimental permutations + CASP13；A1773 target/representation/seed units per truth track; B83 finite targets each metric,200 permutations。绘制筛选：`A q3_native; B U1,CASP13 invitees,own,q3,AF2 single`。

## USAddedValue1

当前位置：父图 Figure S11，Section 1；Current PDF page 18 caption; source Markdown figure order。

Frozen diagnostic validation in the historical retained group set uses 52 validation groups with endpoint/layout-specific target support. (A) MAE reduction for the external Q3 boundary criterion. (B) MAE reduction for the external strict-atom 8 Å long-range contact-AP criterion. The primary layout uses a 97.5% interval; portable, condition-only and strict layouts retain their saved 95% intervals and source definitions; positive MAE(T) minus MAE(augmented) denotes diagnostic improvement. Only the two upper external-criterion panels are displayed; lower C–D panels of the full component are omitted, rather than silently described as visible. Sources: `figures/publication/USX145_values.tsv`.

核对记录：历史冻结诊断验证组；52 validation groups; endpoint/layout-specific target counts retained。绘制筛选：`Only top two external criteria; lower C/D cropped`。

## USAddedValue2

当前位置：父图 Figure S11，Section 2；Current PDF page 18 caption; source Markdown figure order。

Historical diagnostic refitting and transfer retain distinct support sets. (A) The WP08 benchmark boundary-criterion analysis uses 119 fit groups and 53 validation groups, with 95% joint fit-and-validation bootstrap intervals from 5,000 draws for adding information, contextual credit or both. (B) Frozen-fit length strata contain 18/24/7/6 groups; they are source strata, not a common denominator to be inferred by summing counts. (C) Directed source-transfer estimates for the boundary criterion. WP07.B, WP07.E and WP08.B mean Workspace analysis WP07, benchmark branch; Workspace analysis WP07, experimental branch; and Workspace analysis WP08, benchmark branch, respectively. The arrows indicate fit source to evaluation source. These stable labels map to WP07.benchmark, WP07.experimental and WP08.benchmark in the dataset/fit_source/target_source fields of the bound diagnostic tables. B and C display saved point estimates without intervals. Sources: `figures/publication/USX234_values.tsv`, `figures/publication/USX235_values.tsv`, `figures/publication/USX236_values.tsv`.

核对记录：历史WP07/WP08诊断组；Refit119 fit/53 validation; length bins18/24/7/6 groups; source-transfer counts in evidence。绘制筛选：`WP08.benchmark|C_seg portable; length strata; C_seg transfer`。
