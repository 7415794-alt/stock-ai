# 금액형 후보 실험 리포트 (2026-12-26 16:32)

- 호출 9000회 · 실패 199 · 한도도달 False · 1310초
- 수집 행: {'amt_fin': 37587, 'amt_rights': 1417, 'amt_major': 13427, 'amt_audit': 3376, 'amt_div': 394, 'amt_pledge': 315, 'amt_rights_doc': 786, 'amt_ins_hist': 9974}
- 커서(종목 진행): {'fin_done_codes': 2572, 'rights_cursor_done': 2475, 'major_cursor_done': 1825, 'audit_cursor_done': 1750} / 전체 2667종목

## 선별 검증 (단독 AUC, 채택 근거 아님)

- recv_growth_gap: {'n': 905, 'codes': 795, 'auc_1d': 0.5046, 'auc_5d': 0.501, 'top20_hit_5d': 0.3867, 'base_hit_5d': 0.4221}
- inv_growth_gap: {'n': 1282, 'codes': 1107, 'auc_1d': 0.5029, 'auc_5d': 0.4921, 'top20_hit_5d': 0.3774, 'base_hit_5d': 0.4126}
- adv_growth_gap: {'n': 382, 'codes': 326, 'auc_1d': 0.4899, 'auc_5d': 0.5246, 'top20_hit_5d': 0.4026, 'base_hit_5d': 0.4005}
- recv_asset: {'n': 2055, 'codes': 973, 'auc_1d': 0.4977, 'auc_5d': 0.4876, 'top20_hit_5d': 0.3358, 'base_hit_5d': 0.3718}
- adv_asset: {'n': 906, 'codes': 449, 'auc_1d': 0.4994, 'auc_5d': 0.5213, 'top20_hit_5d': 0.3407, 'base_hit_5d': 0.3521}
- div_yield_rep: {'n': 371, 'codes': 245, 'auc_1d': 0.4954, 'auc_5d': 0.5607, 'top20_hit_5d': 0.5658, 'base_hit_5d': 0.4528}
- pledge_ratio_total: {'n': 12, 'note': '표본 부족'}
- rights_dilution: {'n': 919, 'codes': 420, 'auc_1d': 0.5031, 'auc_5d': 0.5062, 'top20_hit_5d': 0.3913, 'base_hit_5d': 0.4233}
- rights_discount: {'n': 245, 'codes': 165, 'auc_1d': 0.5135, 'auc_5d': 0.5181, 'top20_hit_5d': 0.4933, 'base_hit_5d': 0.4327}
- major_ctr_rate: {'n': 6565, 'codes': 739, 'auc_1d': 0.4822, 'auc_5d': 0.4996, 'top20_hit_5d': 0.4349, 'base_hit_5d': 0.4588}
- audit_nonclean: {'n': 3228, 'codes': 1081, 'auc_1d': 0.4759, 'auc_5d': 0.5168, 'top20_hit_5d': 0.3981, 'base_hit_5d': 0.3981}
