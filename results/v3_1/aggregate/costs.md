# Recorded training and evaluation costs

| Run | Optimizer steps | Train seconds | Eval seconds | Peak GPU GiB | InsCL preprocessing seconds |
| --- | --- | --- | --- | --- | --- |
| v31_no_replay_ce_instrdialog_seed456 | 527 | 281.741 | 194.372 | 25.460 | — |
| v31_no_replay_ce_instrdialog_seed789 | 527 | 276.143 | 199.539 | 25.460 | — |
| v31_no_replay_ce_instrdialog_seed42 | 527 | 267.468 | 187.426 | 25.460 | — |
| v31_no_replay_ce_instrdialogpp_seed456 | 1059 | 802.465 | 669.753 | 42.962 | — |
| v31_no_replay_ce_instrdialogpp_seed789 | 1059 | 798.808 | 670.535 | 42.962 | — |
| v31_no_replay_ce_instrdialogpp_seed42 | 1059 | 772.508 | 642.077 | 42.960 | — |
| v31_no_replay_ce_opsd_instrdialog_seed456 | 527 | 718.552 | 181.648 | 34.586 | — |
| v31_no_replay_ce_opsd_instrdialog_seed789 | 527 | 733.423 | 184.422 | 34.587 | — |
| v31_no_replay_ce_opsd_instrdialog_seed42 | 527 | 734.062 | 194.250 | 34.587 | — |
| v31_no_replay_ce_opsd_instrdialogpp_seed456 | 1059 | 1628.731 | 664.573 | 44.859 | — |
| v31_no_replay_ce_opsd_instrdialogpp_seed789 | 1059 | 1681.240 | 698.971 | 45.985 | — |
| v31_no_replay_ce_opsd_instrdialogpp_seed42 | 1059 | 1644.833 | 639.034 | 44.648 | — |
| v31_dual_replay_related_only_ce_opsd_instrdialog_seed456 | 527 | 753.957 | 195.000 | 34.586 | — |
| v31_dual_replay_related_only_ce_opsd_instrdialog_seed789 | 527 | 753.811 | 192.110 | 34.600 | — |
| v31_dual_replay_related_only_ce_opsd_instrdialog_seed42 | 527 | 781.015 | 202.975 | 34.600 | — |
| v31_dual_replay_related_only_ce_opsd_instrdialogpp_seed456 | 1059 | 1680.324 | 665.029 | 46.122 | — |
| v31_dual_replay_related_only_ce_opsd_instrdialogpp_seed789 | 1059 | 1629.377 | 636.268 | 44.648 | — |
| v31_dual_replay_related_only_ce_opsd_instrdialogpp_seed42 | 1059 | 1676.704 | 681.082 | 44.648 | — |
| v31_dual_replay_degraded_only_ce_opsd_instrdialog_seed456 | 527 | 812.272 | 213.276 | 34.586 | — |
| v31_dual_replay_degraded_only_ce_opsd_instrdialog_seed789 | 527 | 788.069 | 193.505 | 34.600 | — |
| v31_dual_replay_degraded_only_ce_opsd_instrdialog_seed42 | 527 | 782.833 | 201.418 | 34.587 | — |
| v31_dual_replay_degraded_only_ce_opsd_instrdialogpp_seed456 | 1059 | 1651.870 | 672.309 | 46.067 | — |
| v31_dual_replay_degraded_only_ce_opsd_instrdialogpp_seed789 | 1059 | 1652.419 | 667.166 | 44.648 | — |
| v31_dual_replay_degraded_only_ce_opsd_instrdialogpp_seed42 | 1059 | 1656.255 | 684.779 | 42.962 | — |
| v31_sdft_reference_ema_adapter_forward_kl_instrdialog_seed456 | 527 | 1708.295 | 410.861 | 26.225 | — |
| v31_sdft_reference_ema_adapter_forward_kl_instrdialog_seed789 | 527 | 1711.274 | 411.116 | 26.202 | — |
| v31_sdft_reference_ema_adapter_forward_kl_instrdialog_seed42 | 527 | 1703.255 | 413.013 | 26.234 | — |
| v31_sdft_reference_ema_adapter_forward_kl_instrdialogpp_seed456 | 1059 | 4030.290 | 1304.373 | 42.082 | — |
| v31_sdft_reference_ema_adapter_forward_kl_instrdialogpp_seed789 | 1059 | 4024.105 | 1307.034 | 42.082 | — |
| v31_sdft_reference_ema_adapter_forward_kl_instrdialogpp_seed42 | 1059 | 3994.929 | 1297.795 | 42.082 | — |
| v31_inscl_reference_local_tags_matched_memory_instrdialog_seed456 | 527 | 399.484 | 207.314 | 25.460 | 96.414 |
| v31_inscl_reference_local_tags_matched_memory_instrdialog_seed789 | 527 | 350.088 | 202.733 | 25.460 | 50.490 |
| v31_inscl_reference_local_tags_matched_memory_instrdialog_seed42 | 527 | 346.627 | 187.699 | 25.460 | 50.406 |
