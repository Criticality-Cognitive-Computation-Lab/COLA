(base) root@autodl-container-c5084a901c-f7f76c82:~/autodl-tmp/task# if [ -f /root/autodl-tmp/.venv/bin/activate ]; then
  source /root/autodl-tmp/.venv/bin/activate
fi

mkdir -p /root/autodl-tmp/runs/table_cmp

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export SHD_DATA_ROOT=/root/autodl-tmp/data/SHD
export SNN_DATA_ROOT=/root/autodl-tmp/data
export GESTURE_ARCHIVE_ROOT="/root/autodl-tmp/data/DVS  Gesture dataset"

if [ ! -e "$SNN_DATA_ROOT/DVSGesture" ]; then
  ln -s "$GESTURE_ARCHIVE_ROOT" "$SNN_DATA_ROOT/DVSGesture"
fi

python - <<'PY'
import torch
print("cuda_available =", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device =", torch.cuda.get_device_name(0))
PY
cuda_available = True
device = NVIDIA vGPU-32GB
(base) root@autodl-container-c5084a901c-f7f76c82:~/autodl-tmp/task# python classification/gesture.py \
  --preset official_benchmark \
  --model-type RLIF \
  --batch-size 64 \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --augment-data \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/gesture_rlif
[init] Gesture RLIF CoLA run (preset=official_benchmark):
       epochs=500 batch=64 hidden=128,128 lr=0.01 wd=0.0 input_gain=40.0(fixed) data_length=200 frame_size=128 agg=none norm_scale(train/test)=(1.00/1.00) state_init=zero eval_state_init=same lyap_state_init=zero lyap_mode=voltage_only lyap_select=voltage_only lyap_warmup=32 init_ff_target_std=0.0 init_ff_start_layer=1 gains=uniform(0.500~20.000,25) update_mode=batch grad_reduction=sum scan_selection=test lyap_target=+0.0000 lyap_tol=0.01 lyap_batches=1 lyap_max_steps=0 lyap_expand=False factor=1.5 steps=8 gain_bounds=(0.5,20.0) expand_tol=0.02 expand_min_span=0.0 augment_data=True val_source=test val_ratio=0.1
[split] explicit test-eval mode active; each epoch and gain scan are scored on test_acc, so results are selection-biased.
[scan] start | gains=[0.5, 1.3125, 2.125, 2.9375, 3.75, 4.5625, 5.375, 6.1875, 7.0, 7.8125, 8.625, 9.4375, 10.25, 11.0625, 11.875, 12.6875, 13.5, 14.3125, 15.125, 15.9375, 16.75, 17.5625, 18.375, 19.1875, 20.0] | scan_epochs=5 | selection=test target_lambda=+0.0000 | train=3876 | test=1012 | lyapunov=test:1012
[scan] test majority-class baseline: class=7 acc=0.1700
[scan] gain=0.5000 rec_scale=0.5000 | lambda_init=-0.04867 lambda_post=-0.03210 | full_init=-0.04867 full_post=-0.03210 | volt_init=-0.04867 volt_post=-0.03210 | lyap_mode=voltage_only | test_acc=0.5593 | test_loss_sum=24.2824 test_loss_step=1.3126
[scan] gain=1.3125 rec_scale=1.3125 | lambda_init=-0.04871 lambda_post=-0.03323 | full_init=-0.04871 full_post=-0.03323 | volt_init=-0.04871 volt_post=-0.03323 | lyap_mode=voltage_only | test_acc=0.5356 | test_loss_sum=23.0676 test_loss_step=1.3647
[scan] gain=2.1250 rec_scale=2.1250 | lambda_init=-0.04878 lambda_post=-0.03272 | full_init=-0.04878 full_post=-0.03272 | volt_init=-0.04878 volt_post=-0.03272 | lyap_mode=voltage_only | test_acc=0.5652 | test_loss_sum=22.6672 test_loss_step=1.3197
[scan] gain=2.9375 rec_scale=2.9375 | lambda_init=-0.04881 lambda_post=-0.03065 | full_init=-0.04881 full_post=-0.03065 | volt_init=-0.04881 volt_post=-0.03065 | lyap_mode=voltage_only | test_acc=0.5771 | test_loss_sum=21.1349 test_loss_step=1.2928
[scan] gain=3.7500 rec_scale=3.7500 | lambda_init=-0.04883 lambda_post=-0.02819 | full_init=-0.04883 full_post=-0.02819 | volt_init=-0.04883 volt_post=-0.02819 | lyap_mode=voltage_only | test_acc=0.5593 | test_loss_sum=22.7104 test_loss_step=1.3506
[scan] gain=4.5625 rec_scale=4.5625 | lambda_init=-0.04897 lambda_post=-0.02949 | full_init=-0.04897 full_post=-0.02949 | volt_init=-0.04897 volt_post=-0.02949 | lyap_mode=voltage_only | test_acc=0.5741 | test_loss_sum=22.8277 test_loss_step=1.3226
[scan] gain=5.3750 rec_scale=5.3750 | lambda_init=-0.04892 lambda_post=-0.03019 | full_init=-0.04892 full_post=-0.03019 | volt_init=-0.04892 volt_post=-0.03019 | lyap_mode=voltage_only | test_acc=0.5395 | test_loss_sum=23.0258 test_loss_step=1.3562
[scan] gain=6.1875 rec_scale=6.1875 | lambda_init=-0.04911 lambda_post=-0.03100 | full_init=-0.04911 full_post=-0.03100 | volt_init=-0.04911 volt_post=-0.03100 | lyap_mode=voltage_only | test_acc=0.5810 | test_loss_sum=20.4931 test_loss_step=1.2858
[scan] gain=7.0000 rec_scale=7.0000 | lambda_init=-0.04909 lambda_post=-0.02836 | full_init=-0.04909 full_post=-0.02836 | volt_init=-0.04909 volt_post=-0.02836 | lyap_mode=voltage_only | test_acc=0.5356 | test_loss_sum=24.0314 test_loss_step=1.4054
[scan] gain=7.8125 rec_scale=7.8125 | lambda_init=-0.04920 lambda_post=-0.03068 | full_init=-0.04920 full_post=-0.03068 | volt_init=-0.04920 volt_post=-0.03068 | lyap_mode=voltage_only | test_acc=0.5781 | test_loss_sum=19.4909 test_loss_step=1.2742
[scan] gain=8.6250 rec_scale=8.6250 | lambda_init=-0.04916 lambda_post=-0.02987 | full_init=-0.04916 full_post=-0.02987 | volt_init=-0.04916 volt_post=-0.02987 | lyap_mode=voltage_only | test_acc=0.5810 | test_loss_sum=21.2065 test_loss_step=1.3261
[scan] gain=9.4375 rec_scale=9.4375 | lambda_init=-0.04906 lambda_post=-0.03017 | full_init=-0.04906 full_post=-0.03017 | volt_init=-0.04906 volt_post=-0.03017 | lyap_mode=voltage_only | test_acc=0.5949 | test_loss_sum=20.0247 test_loss_step=1.2789
[scan] gain=10.2500 rec_scale=10.2500 | lambda_init=-0.04903 lambda_post=-0.02732 | full_init=-0.04903 full_post=-0.02732 | volt_init=-0.04903 volt_post=-0.02732 | lyap_mode=voltage_only | test_acc=0.5652 | test_loss_sum=21.7618 test_loss_step=1.2761
[scan] gain=11.0625 rec_scale=11.0625 | lambda_init=-0.04903 lambda_post=-0.03430 | full_init=-0.04903 full_post=-0.03430 | volt_init=-0.04903 volt_post=-0.03430 | lyap_mode=voltage_only | test_acc=0.6314 | test_loss_sum=21.3784 test_loss_step=1.2655
[scan] gain=11.8750 rec_scale=11.8750 | lambda_init=-0.04870 lambda_post=-0.03322 | full_init=-0.04870 full_post=-0.03322 | volt_init=-0.04870 volt_post=-0.03322 | lyap_mode=voltage_only | test_acc=0.6047 | test_loss_sum=19.8610 test_loss_step=1.2868
[scan] gain=12.6875 rec_scale=12.6875 | lambda_init=-0.04829 lambda_post=-0.02969 | full_init=-0.04829 full_post=-0.02969 | volt_init=-0.04829 volt_post=-0.02969 | lyap_mode=voltage_only | test_acc=0.5721 | test_loss_sum=21.7085 test_loss_step=1.3355
[scan] gain=13.5000 rec_scale=13.5000 | lambda_init=-0.04760 lambda_post=-0.03101 | full_init=-0.04760 full_post=-0.03101 | volt_init=-0.04760 volt_post=-0.03101 | lyap_mode=voltage_only | test_acc=0.5820 | test_loss_sum=22.7700 test_loss_step=1.3440
[scan] gain=14.3125 rec_scale=14.3125 | lambda_init=-0.04472 lambda_post=-0.03057 | full_init=-0.04472 full_post=-0.03057 | volt_init=-0.04472 volt_post=-0.03057 | lyap_mode=voltage_only | test_acc=0.5603 | test_loss_sum=22.9905 test_loss_step=1.3734
[scan] gain=15.1250 rec_scale=15.1250 | lambda_init=-0.04107 lambda_post=-0.03014 | full_init=-0.04107 full_post=-0.03014 | volt_init=-0.04107 volt_post=-0.03014 | lyap_mode=voltage_only | test_acc=0.6107 | test_loss_sum=20.5225 test_loss_step=1.3075
[scan] gain=15.9375 rec_scale=15.9375 | lambda_init=-0.02121 lambda_post=-0.02929 | full_init=-0.02121 full_post=-0.02929 | volt_init=-0.02121 volt_post=-0.02929 | lyap_mode=voltage_only | test_acc=0.5958 | test_loss_sum=24.8671 test_loss_step=1.3596
[scan] gain=16.7500 rec_scale=16.7500 | lambda_init=+0.00446 lambda_post=-0.02998 | full_init=+0.00446 full_post=-0.02998 | volt_init=+0.00446 volt_post=-0.02998 | lyap_mode=voltage_only | test_acc=0.5702 | test_loss_sum=24.4754 test_loss_step=1.3697
[scan] gain=17.5625 rec_scale=17.5625 | lambda_init=+0.01224 lambda_post=-0.03129 | full_init=+0.01224 full_post=-0.03129 | volt_init=+0.01224 volt_post=-0.03129 | lyap_mode=voltage_only | test_acc=0.6008 | test_loss_sum=19.6195 test_loss_step=1.3080
[scan] gain=18.3750 rec_scale=18.3750 | lambda_init=+0.01552 lambda_post=-0.02767 | full_init=+0.01552 full_post=-0.02767 | volt_init=+0.01552 volt_post=-0.02767 | lyap_mode=voltage_only | test_acc=0.5731 | test_loss_sum=22.6595 test_loss_step=1.3229
[scan] gain=19.1875 rec_scale=19.1875 | lambda_init=+0.02360 lambda_post=-0.02568 | full_init=+0.02360 full_post=-0.02568 | volt_init=+0.02360 volt_post=-0.02568 | lyap_mode=voltage_only | test_acc=0.6057 | test_loss_sum=24.0823 test_loss_step=1.3650
[scan] gain=20.0000 rec_scale=20.0000 | lambda_init=+0.02246 lambda_post=-0.02805 | full_init=+0.02246 full_post=-0.02805 | volt_init=+0.02246 volt_post=-0.02805 | lyap_mode=voltage_only | test_acc=0.5899 | test_loss_sum=21.9155 test_loss_step=1.3528
[scan] selected_gain=11.0625 selected_rec_scale=11.0625 | selected_lambda_init=-0.04903 selected_lambda_post=-0.03430 | selected_full_init=-0.04903 selected_full_post=-0.03430 | selected_volt_init=-0.04903 selected_volt_post=-0.03430 | best_test_acc=0.6314 | best_test_loss_sum=21.3784 | selection_reason=candidate_key
[scan] critical target crossed near gain [15.9375, 16.7500] with lambda [-0.02121, +0.00446] | estimated_gain=16.6059
[scan] near-critical best_test_acc=0.5702 at gain=16.7500 (lambda=+0.00446) | overall_best_test_acc=0.6314 at gain=11.0625 | delta=-0.0613
epoch 001 | train_loss=37.5101 train_acc=0.3550 | test_loss_sum=27.5001 test_loss_step=1.5317 test_acc=0.4980 | lr=0.010000
epoch 002 | train_loss=36.7566 train_acc=0.4229 | test_loss_sum=21.5045 test_loss_step=1.4466 test_acc=0.5415 | lr=0.010000
epoch 003 | train_loss=36.1659 train_acc=0.4391 | test_loss_sum=32.1956 test_loss_step=1.4269 test_acc=0.5158 | lr=0.010000
epoch 004 | train_loss=34.3096 train_acc=0.4608 | test_loss_sum=21.3875 test_loss_step=1.3218 test_acc=0.5929 | lr=0.010000
epoch 005 | train_loss=31.2833 train_acc=0.4936 | test_loss_sum=19.1536 test_loss_step=1.2472 test_acc=0.5899 | lr=0.010000
epoch 006 | train_loss=34.1810 train_acc=0.4737 | test_loss_sum=20.0400 test_loss_step=1.2396 test_acc=0.5919 | lr=0.010000
epoch 007 | train_loss=32.6366 train_acc=0.4925 | test_loss_sum=15.8664 test_loss_step=1.1581 test_acc=0.6156 | lr=0.010000
epoch 008 | train_loss=33.5352 train_acc=0.4807 | test_loss_sum=19.6899 test_loss_step=1.2373 test_acc=0.6038 | lr=0.010000
epoch 009 | train_loss=32.4264 train_acc=0.4863 | test_loss_sum=12.6753 test_loss_step=1.1856 test_acc=0.6947 | lr=0.010000
epoch 010 | train_loss=31.4883 train_acc=0.4884 | test_loss_sum=13.0908 test_loss_step=1.2312 test_acc=0.6156 | lr=0.010000
epoch 011 | train_loss=31.8565 train_acc=0.4930 | test_loss_sum=16.0344 test_loss_step=1.1618 test_acc=0.6739 | lr=0.009000
epoch 012 | train_loss=31.7764 train_acc=0.4930 | test_loss_sum=18.7057 test_loss_step=1.2067 test_acc=0.5800 | lr=0.009000
epoch 013 | train_loss=31.2695 train_acc=0.4990 | test_loss_sum=17.4588 test_loss_step=1.2115 test_acc=0.5899 | lr=0.009000
epoch 014 | train_loss=30.1142 train_acc=0.5070 | test_loss_sum=13.4028 test_loss_step=1.1818 test_acc=0.6146 | lr=0.009000
epoch 015 | train_loss=29.8666 train_acc=0.5157 | test_loss_sum=15.3911 test_loss_step=1.1598 test_acc=0.6551 | lr=0.009000
epoch 016 | train_loss=29.8381 train_acc=0.5289 | test_loss_sum=19.5461 test_loss_step=1.1633 test_acc=0.6621 | lr=0.009000
epoch 017 | train_loss=29.9101 train_acc=0.5297 | test_loss_sum=19.1524 test_loss_step=1.1414 test_acc=0.6097 | lr=0.009000
epoch 018 | train_loss=29.3951 train_acc=0.5335 | test_loss_sum=16.4322 test_loss_step=1.1448 test_acc=0.6097 | lr=0.009000
epoch 019 | train_loss=31.1687 train_acc=0.5263 | test_loss_sum=10.7526 test_loss_step=1.1118 test_acc=0.6571 | lr=0.009000
epoch 020 | train_loss=28.5602 train_acc=0.5312 | test_loss_sum=12.0938 test_loss_step=1.0908 test_acc=0.6719 | lr=0.009000
epoch 021 | train_loss=29.2700 train_acc=0.5384 | test_loss_sum=12.0091 test_loss_step=1.1101 test_acc=0.6265 | lr=0.008100
epoch 022 | train_loss=27.9393 train_acc=0.5454 | test_loss_sum=15.2696 test_loss_step=1.1008 test_acc=0.6423 | lr=0.008100
epoch 023 | train_loss=29.1650 train_acc=0.5353 | test_loss_sum=11.5028 test_loss_step=1.1124 test_acc=0.6937 | lr=0.008100
epoch 024 | train_loss=28.2520 train_acc=0.5673 | test_loss_sum=11.2154 test_loss_step=1.0590 test_acc=0.6838 | lr=0.008100
epoch 025 | train_loss=29.1299 train_acc=0.5493 | test_loss_sum=15.6531 test_loss_step=1.0747 test_acc=0.6789 | lr=0.008100
epoch 026 | train_loss=27.8978 train_acc=0.5552 | test_loss_sum=14.6416 test_loss_step=1.0485 test_acc=0.6848 | lr=0.008100
epoch 027 | train_loss=28.1197 train_acc=0.5604 | test_loss_sum=15.2045 test_loss_step=1.0707 test_acc=0.6828 | lr=0.008100
epoch 028 | train_loss=28.8526 train_acc=0.5493 | test_loss_sum=12.8251 test_loss_step=1.0565 test_acc=0.7312 | lr=0.008100
epoch 029 | train_loss=27.6225 train_acc=0.5521 | test_loss_sum=11.3956 test_loss_step=1.0560 test_acc=0.7638 | lr=0.008100
epoch 030 | train_loss=27.4728 train_acc=0.5580 | test_loss_sum=11.8537 test_loss_step=1.0443 test_acc=0.7332 | lr=0.008100
epoch 031 | train_loss=27.7064 train_acc=0.5596 | test_loss_sum=18.4975 test_loss_step=1.0647 test_acc=0.6838 | lr=0.007290
epoch 032 | train_loss=28.9645 train_acc=0.5668 | test_loss_sum=12.3092 test_loss_step=1.0392 test_acc=0.7431 | lr=0.007290
epoch 033 | train_loss=26.5805 train_acc=0.5766 | test_loss_sum=12.0377 test_loss_step=1.0422 test_acc=0.6907 | lr=0.007290
epoch 034 | train_loss=26.3022 train_acc=0.5797 | test_loss_sum=11.1305 test_loss_step=1.0522 test_acc=0.7194 | lr=0.007290
epoch 035 | train_loss=27.7251 train_acc=0.5694 | test_loss_sum=14.7433 test_loss_step=1.0592 test_acc=0.7154 | lr=0.007290
epoch 036 | train_loss=28.5544 train_acc=0.5689 | test_loss_sum=10.8796 test_loss_step=1.0130 test_acc=0.7609 | lr=0.007290
epoch 037 | train_loss=26.1287 train_acc=0.5761 | test_loss_sum=11.0046 test_loss_step=1.0305 test_acc=0.7125 | lr=0.007290
epoch 038 | train_loss=26.3943 train_acc=0.5802 | test_loss_sum=11.9961 test_loss_step=1.0202 test_acc=0.7006 | lr=0.007290
epoch 039 | train_loss=25.8995 train_acc=0.5877 | test_loss_sum=11.1593 test_loss_step=1.0045 test_acc=0.7243 | lr=0.007290
epoch 040 | train_loss=25.5551 train_acc=0.5895 | test_loss_sum=11.7948 test_loss_step=1.0244 test_acc=0.7115 | lr=0.007290
epoch 041 | train_loss=27.4311 train_acc=0.5679 | test_loss_sum=12.4535 test_loss_step=1.0228 test_acc=0.7391 | lr=0.006561
epoch 042 | train_loss=26.3790 train_acc=0.5844 | test_loss_sum=13.7120 test_loss_step=1.0220 test_acc=0.7184 | lr=0.006561
epoch 043 | train_loss=26.5423 train_acc=0.5720 | test_loss_sum=15.8083 test_loss_step=1.0291 test_acc=0.6660 | lr=0.006561
epoch 044 | train_loss=25.9732 train_acc=0.5867 | test_loss_sum=10.6103 test_loss_step=1.0090 test_acc=0.7688 | lr=0.006561
epoch 045 | train_loss=26.4406 train_acc=0.5983 | test_loss_sum=13.8648 test_loss_step=1.0152 test_acc=0.7619 | lr=0.006561
epoch 046 | train_loss=24.7429 train_acc=0.5962 | test_loss_sum=10.9186 test_loss_step=0.9863 test_acc=0.7668 | lr=0.006561
epoch 047 | train_loss=25.2706 train_acc=0.5890 | test_loss_sum=13.0271 test_loss_step=1.0027 test_acc=0.7362 | lr=0.006561
epoch 048 | train_loss=27.1849 train_acc=0.5838 | test_loss_sum=12.4672 test_loss_step=0.9811 test_acc=0.7302 | lr=0.006561
epoch 049 | train_loss=26.2432 train_acc=0.5867 | test_loss_sum=12.4747 test_loss_step=0.9831 test_acc=0.7816 | lr=0.006561
epoch 050 | train_loss=25.3241 train_acc=0.5942 | test_loss_sum=13.8619 test_loss_step=0.9699 test_acc=0.7757 | lr=0.006561
epoch 051 | train_loss=26.2054 train_acc=0.6055 | test_loss_sum=10.8541 test_loss_step=0.9625 test_acc=0.7322 | lr=0.005905
epoch 052 | train_loss=25.3953 train_acc=0.5960 | test_loss_sum=10.0011 test_loss_step=0.9851 test_acc=0.7787 | lr=0.005905
epoch 053 | train_loss=24.8673 train_acc=0.6099 | test_loss_sum=11.8938 test_loss_step=0.9879 test_acc=0.7460 | lr=0.005905
epoch 054 | train_loss=25.3023 train_acc=0.6060 | test_loss_sum=12.2181 test_loss_step=0.9713 test_acc=0.7372 | lr=0.005905
epoch 055 | train_loss=26.6527 train_acc=0.5998 | test_loss_sum=10.1285 test_loss_step=0.9890 test_acc=0.7401 | lr=0.005905
epoch 056 | train_loss=24.6336 train_acc=0.6182 | test_loss_sum=12.2568 test_loss_step=0.9868 test_acc=0.7036 | lr=0.005905
epoch 057 | train_loss=24.5233 train_acc=0.6109 | test_loss_sum=16.3634 test_loss_step=0.9720 test_acc=0.7559 | lr=0.005905
epoch 058 | train_loss=24.6870 train_acc=0.6138 | test_loss_sum=17.8412 test_loss_step=0.9958 test_acc=0.7243 | lr=0.005905
epoch 059 | train_loss=25.7570 train_acc=0.5988 | test_loss_sum=13.5815 test_loss_step=0.9741 test_acc=0.7154 | lr=0.005905
epoch 060 | train_loss=24.6114 train_acc=0.6138 | test_loss_sum=13.9059 test_loss_step=0.9634 test_acc=0.7065 | lr=0.005905
epoch 061 | train_loss=27.0307 train_acc=0.6058 | test_loss_sum=11.7682 test_loss_step=0.9619 test_acc=0.7599 | lr=0.005314
epoch 062 | train_loss=25.1090 train_acc=0.6081 | test_loss_sum=11.0498 test_loss_step=0.9783 test_acc=0.7243 | lr=0.005314
epoch 063 | train_loss=25.8830 train_acc=0.5937 | test_loss_sum=12.1624 test_loss_step=0.9548 test_acc=0.7065 | lr=0.005314
epoch 064 | train_loss=25.4005 train_acc=0.6091 | test_loss_sum=12.8608 test_loss_step=0.9546 test_acc=0.6957 | lr=0.005314
epoch 065 | train_loss=24.5473 train_acc=0.6135 | test_loss_sum=11.6166 test_loss_step=0.9692 test_acc=0.7698 | lr=0.005314
epoch 066 | train_loss=25.8000 train_acc=0.6024 | test_loss_sum=13.8036 test_loss_step=0.9857 test_acc=0.7253 | lr=0.005314
epoch 067 | train_loss=24.6262 train_acc=0.5903 | test_loss_sum=16.3446 test_loss_step=0.9756 test_acc=0.7006 | lr=0.005314
epoch 068 | train_loss=25.6134 train_acc=0.6055 | test_loss_sum=12.5121 test_loss_step=0.9580 test_acc=0.7470 | lr=0.005314
epoch 069 | train_loss=23.8824 train_acc=0.6066 | test_loss_sum=16.9313 test_loss_step=0.9817 test_acc=0.7263 | lr=0.005314
epoch 070 | train_loss=24.8599 train_acc=0.6063 | test_loss_sum=14.7427 test_loss_step=0.9803 test_acc=0.7055 | lr=0.005314
epoch 071 | train_loss=25.7790 train_acc=0.6011 | test_loss_sum=10.4520 test_loss_step=0.9624 test_acc=0.7362 | lr=0.004783
epoch 072 | train_loss=24.3317 train_acc=0.6094 | test_loss_sum=12.8678 test_loss_step=0.9551 test_acc=0.7589 | lr=0.004783
epoch 073 | train_loss=23.9044 train_acc=0.6189 | test_loss_sum=11.4538 test_loss_step=0.9461 test_acc=0.7767 | lr=0.004783
epoch 074 | train_loss=23.9504 train_acc=0.6029 | test_loss_sum=11.9827 test_loss_step=0.9700 test_acc=0.6818 | lr=0.004783
epoch 075 | train_loss=24.2915 train_acc=0.6140 | test_loss_sum=11.3049 test_loss_step=0.9464 test_acc=0.7599 | lr=0.004783
epoch 076 | train_loss=23.2659 train_acc=0.6269 | test_loss_sum=13.2015 test_loss_step=0.9550 test_acc=0.7500 | lr=0.004783
epoch 077 | train_loss=23.5116 train_acc=0.6249 | test_loss_sum=12.2751 test_loss_step=0.9315 test_acc=0.7411 | lr=0.004783
epoch 078 | train_loss=24.1767 train_acc=0.6218 | test_loss_sum=12.4147 test_loss_step=0.9366 test_acc=0.7599 | lr=0.004783
epoch 079 | train_loss=23.4912 train_acc=0.6305 | test_loss_sum=12.1046 test_loss_step=0.9448 test_acc=0.7737 | lr=0.004783
epoch 080 | train_loss=23.5687 train_acc=0.6218 | test_loss_sum=12.1329 test_loss_step=0.9201 test_acc=0.7915 | lr=0.004783
epoch 081 | train_loss=23.8304 train_acc=0.6220 | test_loss_sum=12.6287 test_loss_step=0.9413 test_acc=0.7589 | lr=0.004305
epoch 082 | train_loss=23.5390 train_acc=0.6215 | test_loss_sum=12.5988 test_loss_step=0.9537 test_acc=0.7816 | lr=0.004305
epoch 083 | train_loss=23.6620 train_acc=0.6321 | test_loss_sum=13.1685 test_loss_step=0.9240 test_acc=0.7698 | lr=0.004305
epoch 084 | train_loss=23.6120 train_acc=0.6360 | test_loss_sum=12.9084 test_loss_step=0.9328 test_acc=0.7648 | lr=0.004305
epoch 085 | train_loss=24.2424 train_acc=0.6275 | test_loss_sum=13.2927 test_loss_step=0.9269 test_acc=0.7283 | lr=0.004305
epoch 086 | train_loss=23.9252 train_acc=0.6215 | test_loss_sum=12.6989 test_loss_step=0.9535 test_acc=0.7806 | lr=0.004305
epoch 087 | train_loss=23.3079 train_acc=0.6285 | test_loss_sum=12.6450 test_loss_step=0.9396 test_acc=0.7480 | lr=0.004305
epoch 088 | train_loss=22.9338 train_acc=0.6419 | test_loss_sum=12.5955 test_loss_step=0.9117 test_acc=0.7619 | lr=0.004305
epoch 089 | train_loss=23.8176 train_acc=0.6249 | test_loss_sum=14.8587 test_loss_step=0.9537 test_acc=0.7213 | lr=0.004305

epoch 090 | train_loss=22.4320 train_acc=0.6445 | test_loss_sum=12.0063 test_loss_step=0.9287 test_acc=0.7451 | lr=0.004305
epoch 091 | train_loss=24.0713 train_acc=0.6427 | test_loss_sum=13.0157 test_loss_step=0.9285 test_acc=0.7579 | lr=0.003874
epoch 092 | train_loss=22.8661 train_acc=0.6388 | test_loss_sum=10.8970 test_loss_step=0.9048 test_acc=0.7638 | lr=0.003874
epoch 093 | train_loss=23.0503 train_acc=0.6476 | test_loss_sum=13.6344 test_loss_step=0.9114 test_acc=0.7134 | lr=0.003874
epoch 094 | train_loss=23.4831 train_acc=0.6450 | test_loss_sum=14.1032 test_loss_step=0.9311 test_acc=0.7253 | lr=0.003874
epoch 095 | train_loss=21.6842 train_acc=0.6489 | test_loss_sum=13.6970 test_loss_step=0.9189 test_acc=0.7717 | lr=0.003874
epoch 096 | train_loss=23.9215 train_acc=0.6458 | test_loss_sum=12.4257 test_loss_step=0.9148 test_acc=0.7925 | lr=0.003874
epoch 097 | train_loss=22.9028 train_acc=0.6535 | test_loss_sum=10.0538 test_loss_step=0.9009 test_acc=0.7698 | lr=0.003874
epoch 098 | train_loss=22.5821 train_acc=0.6460 | test_loss_sum=13.0873 test_loss_step=0.8916 test_acc=0.7836 | lr=0.003874
epoch 099 | train_loss=24.2374 train_acc=0.6352 | test_loss_sum=11.3269 test_loss_step=0.8851 test_acc=0.7540 | lr=0.003874
epoch 100 | train_loss=23.2163 train_acc=0.6396 | test_loss_sum=8.9644 test_loss_step=0.8947 test_acc=0.8024 | lr=0.003874
epoch 101 | train_loss=22.5891 train_acc=0.6558 | test_loss_sum=10.3186 test_loss_step=0.8713 test_acc=0.7895 | lr=0.003487
epoch 102 | train_loss=21.1049 train_acc=0.6713 | test_loss_sum=12.0317 test_loss_step=0.8639 test_acc=0.7569 | lr=0.003487
epoch 103 | train_loss=23.1921 train_acc=0.6434 | test_loss_sum=10.7656 test_loss_step=0.8783 test_acc=0.7628 | lr=0.003487
epoch 104 | train_loss=22.6158 train_acc=0.6509 | test_loss_sum=10.3234 test_loss_step=0.8586 test_acc=0.7885 | lr=0.003487
epoch 105 | train_loss=23.3019 train_acc=0.6486 | test_loss_sum=10.0976 test_loss_step=0.8515 test_acc=0.8251 | lr=0.003487
epoch 106 | train_loss=22.3056 train_acc=0.6584 | test_loss_sum=10.6822 test_loss_step=0.8750 test_acc=0.7737 | lr=0.003487
epoch 107 | train_loss=22.8661 train_acc=0.6610 | test_loss_sum=12.8703 test_loss_step=0.8495 test_acc=0.7698 | lr=0.003487
epoch 108 | train_loss=22.0499 train_acc=0.6674 | test_loss_sum=12.1571 test_loss_step=0.8562 test_acc=0.8034 | lr=0.003487
epoch 109 | train_loss=23.0231 train_acc=0.6582 | test_loss_sum=10.7742 test_loss_step=0.8601 test_acc=0.8093 | lr=0.003487
epoch 110 | train_loss=22.8046 train_acc=0.6643 | test_loss_sum=11.0365 test_loss_step=0.8596 test_acc=0.8063 | lr=0.003487
epoch 111 | train_loss=22.4453 train_acc=0.6649 | test_loss_sum=11.3866 test_loss_step=0.8597 test_acc=0.7747 | lr=0.003138
epoch 112 | train_loss=22.0329 train_acc=0.6579 | test_loss_sum=10.3839 test_loss_step=0.8635 test_acc=0.8043 | lr=0.003138
epoch 113 | train_loss=24.1234 train_acc=0.6631 | test_loss_sum=9.2875 test_loss_step=0.8576 test_acc=0.8103 | lr=0.003138
epoch 114 | train_loss=22.5273 train_acc=0.6713 | test_loss_sum=10.2253 test_loss_step=0.8566 test_acc=0.8034 | lr=0.003138
epoch 115 | train_loss=20.7366 train_acc=0.6744 | test_loss_sum=10.1118 test_loss_step=0.8491 test_acc=0.8063 | lr=0.003138
epoch 116 | train_loss=21.7623 train_acc=0.6731 | test_loss_sum=9.5656 test_loss_step=0.8602 test_acc=0.7925 | lr=0.003138
epoch 117 | train_loss=22.5402 train_acc=0.6638 | test_loss_sum=9.7387 test_loss_step=0.8579 test_acc=0.8281 | lr=0.003138
epoch 118 | train_loss=21.8725 train_acc=0.6747 | test_loss_sum=11.0608 test_loss_step=0.8527 test_acc=0.7846 | lr=0.003138
epoch 119 | train_loss=22.5950 train_acc=0.6649 | test_loss_sum=11.4030 test_loss_step=0.8459 test_acc=0.8192 | lr=0.003138
epoch 120 | train_loss=23.4390 train_acc=0.6574 | test_loss_sum=9.7211 test_loss_step=0.8603 test_acc=0.8202 | lr=0.003138
epoch 121 | train_loss=23.5461 train_acc=0.6641 | test_loss_sum=9.8271 test_loss_step=0.8551 test_acc=0.8024 | lr=0.002824
epoch 122 | train_loss=21.8441 train_acc=0.6767 | test_loss_sum=10.2555 test_loss_step=0.8437 test_acc=0.8063 | lr=0.002824
epoch 123 | train_loss=22.1811 train_acc=0.6705 | test_loss_sum=8.8260 test_loss_step=0.8584 test_acc=0.8241 | lr=0.002824
epoch 124 | train_loss=22.1639 train_acc=0.6638 | test_loss_sum=9.5385 test_loss_step=0.8435 test_acc=0.8291 | lr=0.002824
epoch 125 | train_loss=21.3405 train_acc=0.6757 | test_loss_sum=9.2441 test_loss_step=0.8431 test_acc=0.8221 | lr=0.002824
epoch 126 | train_loss=21.7850 train_acc=0.6775 | test_loss_sum=10.2304 test_loss_step=0.8452 test_acc=0.8103 | lr=0.002824
epoch 127 | train_loss=22.9758 train_acc=0.6641 | test_loss_sum=9.5839 test_loss_step=0.8445 test_acc=0.8093 | lr=0.002824
epoch 128 | train_loss=22.1812 train_acc=0.6700 | test_loss_sum=10.3885 test_loss_step=0.8549 test_acc=0.7806 | lr=0.002824
epoch 129 | train_loss=22.3992 train_acc=0.6687 | test_loss_sum=10.2455 test_loss_step=0.8415 test_acc=0.8123 | lr=0.002824
epoch 130 | train_loss=22.1554 train_acc=0.6754 | test_loss_sum=8.8324 test_loss_step=0.8569 test_acc=0.8043 | lr=0.002824
epoch 131 | train_loss=22.4206 train_acc=0.6682 | test_loss_sum=8.4160 test_loss_step=0.8320 test_acc=0.8281 | lr=0.002542
epoch 132 | train_loss=21.9622 train_acc=0.6793 | test_loss_sum=7.6632 test_loss_step=0.8217 test_acc=0.8350 | lr=0.002542
epoch 133 | train_loss=21.4745 train_acc=0.6806 | test_loss_sum=8.4180 test_loss_step=0.8384 test_acc=0.8251 | lr=0.002542
epoch 134 | train_loss=22.3714 train_acc=0.6798 | test_loss_sum=8.4226 test_loss_step=0.8128 test_acc=0.8320 | lr=0.002542
epoch 135 | train_loss=21.5654 train_acc=0.6734 | test_loss_sum=9.2072 test_loss_step=0.8341 test_acc=0.8221 | lr=0.002542
epoch 136 | train_loss=21.9118 train_acc=0.6927 | test_loss_sum=9.0564 test_loss_step=0.8176 test_acc=0.8281 | lr=0.002542
epoch 137 | train_loss=22.0303 train_acc=0.6886 | test_loss_sum=10.1134 test_loss_step=0.8304 test_acc=0.8202 | lr=0.002542
epoch 138 | train_loss=22.1806 train_acc=0.6757 | test_loss_sum=9.4922 test_loss_step=0.8405 test_acc=0.8172 | lr=0.002542
epoch 139 | train_loss=22.5413 train_acc=0.6638 | test_loss_sum=9.2521 test_loss_step=0.8130 test_acc=0.8310 | lr=0.002542
epoch 140 | train_loss=21.8666 train_acc=0.6809 | test_loss_sum=8.2743 test_loss_step=0.8266 test_acc=0.8350 | lr=0.002542
epoch 141 | train_loss=21.8120 train_acc=0.6811 | test_loss_sum=11.4882 test_loss_step=0.8213 test_acc=0.8014 | lr=0.002288
epoch 142 | train_loss=21.1367 train_acc=0.6907 | test_loss_sum=10.7335 test_loss_step=0.8139 test_acc=0.8271 | lr=0.002288
epoch 143 | train_loss=21.9065 train_acc=0.6932 | test_loss_sum=10.4291 test_loss_step=0.8093 test_acc=0.8172 | lr=0.002288
epoch 144 | train_loss=21.0425 train_acc=0.6834 | test_loss_sum=9.1150 test_loss_step=0.7933 test_acc=0.8231 | lr=0.002288
epoch 145 | train_loss=21.0202 train_acc=0.6863 | test_loss_sum=9.9239 test_loss_step=0.7977 test_acc=0.8300 | lr=0.002288
epoch 146 | train_loss=22.3013 train_acc=0.6894 | test_loss_sum=7.4858 test_loss_step=0.8053 test_acc=0.8350 | lr=0.002288
epoch 147 | train_loss=22.7933 train_acc=0.6734 | test_loss_sum=9.6828 test_loss_step=0.8168 test_acc=0.8251 | lr=0.002288
epoch 148 | train_loss=21.3559 train_acc=0.6896 | test_loss_sum=9.4451 test_loss_step=0.8183 test_acc=0.8281 | lr=0.002288
epoch 149 | train_loss=21.9621 train_acc=0.6703 | test_loss_sum=9.1943 test_loss_step=0.8109 test_acc=0.8182 | lr=0.002288
epoch 150 | train_loss=20.9506 train_acc=0.6889 | test_loss_sum=10.8087 test_loss_step=0.8127 test_acc=0.8103 | lr=0.002288
epoch 151 | train_loss=21.4865 train_acc=0.6889 | test_loss_sum=10.9575 test_loss_step=0.8141 test_acc=0.7994 | lr=0.002059
epoch 152 | train_loss=22.2914 train_acc=0.6855 | test_loss_sum=9.5327 test_loss_step=0.8123 test_acc=0.8192 | lr=0.002059
epoch 153 | train_loss=22.6277 train_acc=0.6798 | test_loss_sum=9.3352 test_loss_step=0.8059 test_acc=0.8399 | lr=0.002059
epoch 154 | train_loss=21.8747 train_acc=0.6819 | test_loss_sum=10.3262 test_loss_step=0.8204 test_acc=0.8251 | lr=0.002059
epoch 155 | train_loss=20.8508 train_acc=0.6878 | test_loss_sum=10.3397 test_loss_step=0.8167 test_acc=0.8202 | lr=0.002059
epoch 156 | train_loss=21.6470 train_acc=0.6935 | test_loss_sum=10.4155 test_loss_step=0.8180 test_acc=0.8063 | lr=0.002059
epoch 157 | train_loss=21.4693 train_acc=0.6930 | test_loss_sum=11.5198 test_loss_step=0.8230 test_acc=0.8103 | lr=0.002059
epoch 158 | train_loss=20.8289 train_acc=0.6847 | test_loss_sum=9.7001 test_loss_step=0.8132 test_acc=0.8221 | lr=0.002059
epoch 159 | train_loss=20.1826 train_acc=0.7121 | test_loss_sum=10.0825 test_loss_step=0.8116 test_acc=0.8320 | lr=0.002059
epoch 160 | train_loss=21.7113 train_acc=0.6971 | test_loss_sum=9.3358 test_loss_step=0.8108 test_acc=0.8350 | lr=0.002059
epoch 161 | train_loss=21.8008 train_acc=0.6878 | test_loss_sum=10.0182 test_loss_step=0.8082 test_acc=0.8241 | lr=0.001853
epoch 162 | train_loss=22.3059 train_acc=0.6801 | test_loss_sum=8.9410 test_loss_step=0.8215 test_acc=0.8281 | lr=0.001853
epoch 163 | train_loss=21.3636 train_acc=0.6912 | test_loss_sum=9.5144 test_loss_step=0.8065 test_acc=0.8330 | lr=0.001853
epoch 164 | train_loss=21.5897 train_acc=0.6816 | test_loss_sum=8.5671 test_loss_step=0.7997 test_acc=0.8350 | lr=0.001853
epoch 165 | train_loss=22.3107 train_acc=0.6834 | test_loss_sum=9.4130 test_loss_step=0.8108 test_acc=0.8251 | lr=0.001853
epoch 166 | train_loss=21.7251 train_acc=0.6863 | test_loss_sum=8.2310 test_loss_step=0.8155 test_acc=0.8439 | lr=0.001853
epoch 167 | train_loss=22.1947 train_acc=0.6894 | test_loss_sum=9.6174 test_loss_step=0.8024 test_acc=0.8310 | lr=0.001853
epoch 168 | train_loss=21.5718 train_acc=0.7002 | test_loss_sum=8.8134 test_loss_step=0.8048 test_acc=0.8251 | lr=0.001853
epoch 169 | train_loss=20.7108 train_acc=0.6907 | test_loss_sum=10.2981 test_loss_step=0.7936 test_acc=0.8271 | lr=0.001853
epoch 170 | train_loss=21.8875 train_acc=0.6847 | test_loss_sum=9.7917 test_loss_step=0.8071 test_acc=0.8251 | lr=0.001853
epoch 171 | train_loss=21.4945 train_acc=0.6940 | test_loss_sum=9.3593 test_loss_step=0.7963 test_acc=0.8182 | lr=0.001668
epoch 172 | train_loss=22.2681 train_acc=0.6974 | test_loss_sum=10.5588 test_loss_step=0.8088 test_acc=0.8004 | lr=0.001668
epoch 173 | train_loss=20.8727 train_acc=0.6948 | test_loss_sum=8.9805 test_loss_step=0.7963 test_acc=0.8281 | lr=0.001668
epoch 174 | train_loss=20.3313 train_acc=0.6984 | test_loss_sum=9.7033 test_loss_step=0.8016 test_acc=0.8123 | lr=0.001668
epoch 175 | train_loss=21.8866 train_acc=0.6969 | test_loss_sum=8.9605 test_loss_step=0.7984 test_acc=0.8291 | lr=0.001668
epoch 176 | train_loss=21.2714 train_acc=0.6989 | test_loss_sum=9.9719 test_loss_step=0.7885 test_acc=0.8261 | lr=0.001668
epoch 177 | train_loss=21.5713 train_acc=0.6981 | test_loss_sum=9.3260 test_loss_step=0.8044 test_acc=0.8172 | lr=0.001668
epoch 178 | train_loss=21.0339 train_acc=0.6847 | test_loss_sum=10.0824 test_loss_step=0.8069 test_acc=0.8182 | lr=0.001668
epoch 179 | train_loss=21.4832 train_acc=0.6925 | test_loss_sum=10.8417 test_loss_step=0.7973 test_acc=0.8142 | lr=0.001668
epoch 180 | train_loss=19.7103 train_acc=0.7046 | test_loss_sum=10.2473 test_loss_step=0.7821 test_acc=0.8241 | lr=0.001668
epoch 181 | train_loss=22.0414 train_acc=0.6948 | test_loss_sum=9.1121 test_loss_step=0.7799 test_acc=0.8340 | lr=0.001501
epoch 182 | train_loss=19.9634 train_acc=0.7134 | test_loss_sum=10.8973 test_loss_step=0.7795 test_acc=0.8261 | lr=0.001501
epoch 183 | train_loss=21.9638 train_acc=0.6958 | test_loss_sum=10.4244 test_loss_step=0.7831 test_acc=0.8251 | lr=0.001501
epoch 184 | train_loss=21.0069 train_acc=0.6979 | test_loss_sum=9.3272 test_loss_step=0.7806 test_acc=0.8320 | lr=0.001501
epoch 185 | train_loss=20.2611 train_acc=0.7036 | test_loss_sum=10.0077 test_loss_step=0.7739 test_acc=0.8221 | lr=0.001501
epoch 186 | train_loss=20.8490 train_acc=0.6997 | test_loss_sum=10.0045 test_loss_step=0.7761 test_acc=0.8172 | lr=0.001501
epoch 187 | train_loss=20.2993 train_acc=0.7126 | test_loss_sum=11.1627 test_loss_step=0.7744 test_acc=0.8132 | lr=0.001501
epoch 188 | train_loss=20.9405 train_acc=0.7036 | test_loss_sum=9.8703 test_loss_step=0.7693 test_acc=0.8310 | lr=0.001501
epoch 189 | train_loss=20.8002 train_acc=0.7067 | test_loss_sum=9.2835 test_loss_step=0.7687 test_acc=0.8379 | lr=0.001501
epoch 190 | train_loss=19.7696 train_acc=0.7092 | test_loss_sum=9.8653 test_loss_step=0.7689 test_acc=0.8370 | lr=0.001501
epoch 191 | train_loss=21.5446 train_acc=0.7038 | test_loss_sum=10.0508 test_loss_step=0.7685 test_acc=0.8291 | lr=0.001351
epoch 192 | train_loss=21.8865 train_acc=0.6930 | test_loss_sum=9.8517 test_loss_step=0.7823 test_acc=0.8261 | lr=0.001351
epoch 193 | train_loss=21.2547 train_acc=0.7036 | test_loss_sum=9.6142 test_loss_step=0.7768 test_acc=0.8360 | lr=0.001351
epoch 194 | train_loss=21.0684 train_acc=0.7082 | test_loss_sum=9.3941 test_loss_step=0.7749 test_acc=0.8439 | lr=0.001351
epoch 195 | train_loss=22.1442 train_acc=0.7002 | test_loss_sum=9.5261 test_loss_step=0.7814 test_acc=0.8300 | lr=0.001351
epoch 196 | train_loss=21.6719 train_acc=0.6945 | test_loss_sum=9.4217 test_loss_step=0.7760 test_acc=0.8389 | lr=0.001351
epoch 197 | train_loss=20.9346 train_acc=0.6994 | test_loss_sum=10.9684 test_loss_step=0.7798 test_acc=0.8261 | lr=0.001351
epoch 198 | train_loss=21.6496 train_acc=0.6997 | test_loss_sum=9.7376 test_loss_step=0.7837 test_acc=0.8271 | lr=0.001351
epoch 199 | train_loss=20.4384 train_acc=0.7041 | test_loss_sum=9.7170 test_loss_step=0.7680 test_acc=0.8340 | lr=0.001351
epoch 200 | train_loss=21.5320 train_acc=0.6940 | test_loss_sum=10.3064 test_loss_step=0.7765 test_acc=0.8360 | lr=0.001351
epoch 201 | train_loss=20.6531 train_acc=0.7069 | test_loss_sum=9.5525 test_loss_step=0.7795 test_acc=0.8350 | lr=0.001216
epoch 202 | train_loss=21.9129 train_acc=0.6909 | test_loss_sum=10.0981 test_loss_step=0.7926 test_acc=0.8350 | lr=0.001216
epoch 203 | train_loss=20.4906 train_acc=0.7108 | test_loss_sum=10.0166 test_loss_step=0.7660 test_acc=0.8172 | lr=0.001216
epoch 204 | train_loss=20.7521 train_acc=0.7030 | test_loss_sum=9.9046 test_loss_step=0.7710 test_acc=0.8251 | lr=0.001216
epoch 205 | train_loss=21.9898 train_acc=0.7033 | test_loss_sum=8.9870 test_loss_step=0.7789 test_acc=0.8409 | lr=0.001216
epoch 206 | train_loss=21.4060 train_acc=0.6999 | test_loss_sum=8.8740 test_loss_step=0.7853 test_acc=0.8399 | lr=0.001216
epoch 207 | train_loss=20.4158 train_acc=0.6974 | test_loss_sum=10.6469 test_loss_step=0.7688 test_acc=0.8251 | lr=0.001216
epoch 208 | train_loss=20.5375 train_acc=0.7028 | test_loss_sum=9.6005 test_loss_step=0.7780 test_acc=0.8310 | lr=0.001216
epoch 209 | train_loss=21.1948 train_acc=0.7100 | test_loss_sum=10.3091 test_loss_step=0.7878 test_acc=0.8093 | lr=0.001216
epoch 210 | train_loss=21.0618 train_acc=0.7108 | test_loss_sum=11.1457 test_loss_step=0.7719 test_acc=0.8123 | lr=0.001216
epoch 211 | train_loss=20.3622 train_acc=0.7098 | test_loss_sum=11.0756 test_loss_step=0.7701 test_acc=0.8211 | lr=0.001094
epoch 212 | train_loss=21.0594 train_acc=0.7051 | test_loss_sum=10.3630 test_loss_step=0.7722 test_acc=0.8231 | lr=0.001094
epoch 213 | train_loss=21.7383 train_acc=0.6966 | test_loss_sum=10.2615 test_loss_step=0.7800 test_acc=0.8162 | lr=0.001094
epoch 214 | train_loss=20.3338 train_acc=0.7085 | test_loss_sum=10.8003 test_loss_step=0.7713 test_acc=0.8241 | lr=0.001094
epoch 215 | train_loss=20.4733 train_acc=0.7126 | test_loss_sum=11.5932 test_loss_step=0.7601 test_acc=0.8261 | lr=0.001094
epoch 216 | train_loss=20.2535 train_acc=0.7113 | test_loss_sum=10.7900 test_loss_step=0.7532 test_acc=0.8261 | lr=0.001094
epoch 217 | train_loss=19.8832 train_acc=0.7041 | test_loss_sum=10.5637 test_loss_step=0.7583 test_acc=0.8261 | lr=0.001094
epoch 218 | train_loss=20.7952 train_acc=0.7082 | test_loss_sum=10.0463 test_loss_step=0.7514 test_acc=0.8310 | lr=0.001094
epoch 219 | train_loss=20.8217 train_acc=0.7036 | test_loss_sum=10.1341 test_loss_step=0.7597 test_acc=0.8379 | lr=0.001094
epoch 220 | train_loss=20.3669 train_acc=0.7219 | test_loss_sum=11.0535 test_loss_step=0.7697 test_acc=0.8221 | lr=0.001094
epoch 221 | train_loss=21.5074 train_acc=0.7126 | test_loss_sum=9.1813 test_loss_step=0.7630 test_acc=0.8360 | lr=0.000985
epoch 222 | train_loss=19.3767 train_acc=0.7255 | test_loss_sum=11.4514 test_loss_step=0.7538 test_acc=0.8261 | lr=0.000985
epoch 223 | train_loss=20.8093 train_acc=0.7219 | test_loss_sum=11.2096 test_loss_step=0.7520 test_acc=0.8261 | lr=0.000985
epoch 224 | train_loss=21.6161 train_acc=0.7157 | test_loss_sum=10.0602 test_loss_step=0.7525 test_acc=0.8389 | lr=0.000985
epoch 225 | train_loss=20.7729 train_acc=0.7245 | test_loss_sum=11.4352 test_loss_step=0.7621 test_acc=0.8271 | lr=0.000985
epoch 226 | train_loss=22.1298 train_acc=0.7082 | test_loss_sum=10.1144 test_loss_step=0.7625 test_acc=0.8360 | lr=0.000985
epoch 227 | train_loss=22.3825 train_acc=0.7036 | test_loss_sum=10.8091 test_loss_step=0.7621 test_acc=0.8330 | lr=0.000985
epoch 228 | train_loss=21.3638 train_acc=0.7023 | test_loss_sum=10.2536 test_loss_step=0.7617 test_acc=0.8360 | lr=0.000985
epoch 229 | train_loss=20.6442 train_acc=0.7100 | test_loss_sum=10.4978 test_loss_step=0.7565 test_acc=0.8310 | lr=0.000985
epoch 230 | train_loss=20.3232 train_acc=0.7085 | test_loss_sum=11.0857 test_loss_step=0.7451 test_acc=0.8340 | lr=0.000985
epoch 231 | train_loss=20.7164 train_acc=0.7175 | test_loss_sum=9.9173 test_loss_step=0.7436 test_acc=0.8330 | lr=0.000886
epoch 232 | train_loss=20.5717 train_acc=0.7116 | test_loss_sum=10.4608 test_loss_step=0.7457 test_acc=0.8330 | lr=0.000886
epoch 233 | train_loss=18.9044 train_acc=0.7278 | test_loss_sum=10.2743 test_loss_step=0.7434 test_acc=0.8379 | lr=0.000886
epoch 234 | train_loss=20.4035 train_acc=0.7288 | test_loss_sum=10.5923 test_loss_step=0.7446 test_acc=0.8360 | lr=0.000886
epoch 235 | train_loss=20.2413 train_acc=0.7270 | test_loss_sum=9.9605 test_loss_step=0.7456 test_acc=0.8370 | lr=0.000886
epoch 236 | train_loss=19.8813 train_acc=0.7237 | test_loss_sum=10.1537 test_loss_step=0.7487 test_acc=0.8320 | lr=0.000886
epoch 237 | train_loss=20.6061 train_acc=0.7126 | test_loss_sum=10.0941 test_loss_step=0.7549 test_acc=0.8300 | lr=0.000886
epoch 238 | train_loss=21.2351 train_acc=0.7139 | test_loss_sum=9.1345 test_loss_step=0.7437 test_acc=0.8419 | lr=0.000886
epoch 239 | train_loss=20.7413 train_acc=0.7154 | test_loss_sum=10.1202 test_loss_step=0.7434 test_acc=0.8379 | lr=0.000886
epoch 240 | train_loss=21.3489 train_acc=0.7116 | test_loss_sum=9.7126 test_loss_step=0.7412 test_acc=0.8449 | lr=0.000886
epoch 241 | train_loss=20.0604 train_acc=0.7232 | test_loss_sum=10.2461 test_loss_step=0.7421 test_acc=0.8379 | lr=0.000798
epoch 242 | train_loss=20.6083 train_acc=0.7214 | test_loss_sum=9.8566 test_loss_step=0.7358 test_acc=0.8419 | lr=0.000798
epoch 243 | train_loss=20.7774 train_acc=0.7178 | test_loss_sum=9.8517 test_loss_step=0.7375 test_acc=0.8458 | lr=0.000798
epoch 244 | train_loss=20.6571 train_acc=0.7178 | test_loss_sum=10.3649 test_loss_step=0.7389 test_acc=0.8379 | lr=0.000798
epoch 245 | train_loss=20.1557 train_acc=0.7183 | test_loss_sum=10.2323 test_loss_step=0.7486 test_acc=0.8350 | lr=0.000798
epoch 246 | train_loss=21.1472 train_acc=0.7224 | test_loss_sum=9.4404 test_loss_step=0.7312 test_acc=0.8458 | lr=0.000798
epoch 247 | train_loss=20.4574 train_acc=0.7175 | test_loss_sum=10.7948 test_loss_step=0.7394 test_acc=0.8340 | lr=0.000798
epoch 248 | train_loss=20.6933 train_acc=0.7239 | test_loss_sum=10.6023 test_loss_step=0.7440 test_acc=0.8300 | lr=0.000798
epoch 249 | train_loss=20.9215 train_acc=0.7227 | test_loss_sum=9.9097 test_loss_step=0.7443 test_acc=0.8350 | lr=0.000798
epoch 250 | train_loss=20.2311 train_acc=0.7149 | test_loss_sum=10.7243 test_loss_step=0.7371 test_acc=0.8310 | lr=0.000798
epoch 251 | train_loss=19.6095 train_acc=0.7245 | test_loss_sum=10.0915 test_loss_step=0.7412 test_acc=0.8340 | lr=0.000718
epoch 252 | train_loss=19.9760 train_acc=0.7227 | test_loss_sum=10.5620 test_loss_step=0.7442 test_acc=0.8350 | lr=0.000718
epoch 253 | train_loss=20.8074 train_acc=0.7188 | test_loss_sum=10.2909 test_loss_step=0.7492 test_acc=0.8389 | lr=0.000718
epoch 254 | train_loss=20.9103 train_acc=0.7201 | test_loss_sum=9.9777 test_loss_step=0.7351 test_acc=0.8449 | lr=0.000718
epoch 255 | train_loss=20.7620 train_acc=0.7152 | test_loss_sum=9.6204 test_loss_step=0.7396 test_acc=0.8439 | lr=0.000718
epoch 256 | train_loss=19.7792 train_acc=0.7263 | test_loss_sum=10.0579 test_loss_step=0.7359 test_acc=0.8458 | lr=0.000718
epoch 257 | train_loss=20.6372 train_acc=0.7286 | test_loss_sum=9.2552 test_loss_step=0.7405 test_acc=0.8498 | lr=0.000718
epoch 258 | train_loss=19.9454 train_acc=0.7227 | test_loss_sum=10.0974 test_loss_step=0.7375 test_acc=0.8419 | lr=0.000718
epoch 259 | train_loss=19.4305 train_acc=0.7245 | test_loss_sum=10.5261 test_loss_step=0.7385 test_acc=0.8379 | lr=0.000718
epoch 260 | train_loss=20.9961 train_acc=0.7188 | test_loss_sum=9.8630 test_loss_step=0.7335 test_acc=0.8439 | lr=0.000718
epoch 261 | train_loss=20.5652 train_acc=0.7239 | test_loss_sum=9.8393 test_loss_step=0.7355 test_acc=0.8508 | lr=0.000646
epoch 262 | train_loss=21.0836 train_acc=0.7214 | test_loss_sum=9.9943 test_loss_step=0.7359 test_acc=0.8468 | lr=0.000646
epoch 263 | train_loss=20.3342 train_acc=0.7247 | test_loss_sum=10.3868 test_loss_step=0.7417 test_acc=0.8399 | lr=0.000646
epoch 264 | train_loss=20.6637 train_acc=0.7237 | test_loss_sum=10.5485 test_loss_step=0.7323 test_acc=0.8409 | lr=0.000646
epoch 265 | train_loss=19.5181 train_acc=0.7361 | test_loss_sum=10.2692 test_loss_step=0.7268 test_acc=0.8478 | lr=0.000646
epoch 266 | train_loss=20.7965 train_acc=0.7167 | test_loss_sum=10.0447 test_loss_step=0.7359 test_acc=0.8488 | lr=0.000646
epoch 267 | train_loss=19.2921 train_acc=0.7270 | test_loss_sum=9.7315 test_loss_step=0.7346 test_acc=0.8508 | lr=0.000646
epoch 268 | train_loss=20.5668 train_acc=0.7201 | test_loss_sum=10.4653 test_loss_step=0.7383 test_acc=0.8508 | lr=0.000646
epoch 269 | train_loss=20.8217 train_acc=0.7141 | test_loss_sum=9.4066 test_loss_step=0.7314 test_acc=0.8547 | lr=0.000646
epoch 270 | train_loss=19.5014 train_acc=0.7332 | test_loss_sum=10.2871 test_loss_step=0.7410 test_acc=0.8458 | lr=0.000646
epoch 271 | train_loss=19.0576 train_acc=0.7353 | test_loss_sum=11.0230 test_loss_step=0.7341 test_acc=0.8399 | lr=0.000581
epoch 272 | train_loss=19.9640 train_acc=0.7263 | test_loss_sum=10.0267 test_loss_step=0.7334 test_acc=0.8498 | lr=0.000581
epoch 273 | train_loss=20.1514 train_acc=0.7237 | test_loss_sum=9.4724 test_loss_step=0.7302 test_acc=0.8508 | lr=0.000581
epoch 274 | train_loss=19.8915 train_acc=0.7337 | test_loss_sum=10.1989 test_loss_step=0.7262 test_acc=0.8468 | lr=0.000581
epoch 275 | train_loss=20.4702 train_acc=0.7268 | test_loss_sum=10.1587 test_loss_step=0.7298 test_acc=0.8488 | lr=0.000581
epoch 276 | train_loss=19.5194 train_acc=0.7227 | test_loss_sum=9.3619 test_loss_step=0.7323 test_acc=0.8547 | lr=0.000581
epoch 277 | train_loss=20.3502 train_acc=0.7255 | test_loss_sum=10.0464 test_loss_step=0.7318 test_acc=0.8488 | lr=0.000581
epoch 278 | train_loss=20.4142 train_acc=0.7242 | test_loss_sum=9.4538 test_loss_step=0.7352 test_acc=0.8577 | lr=0.000581
epoch 279 | train_loss=20.1464 train_acc=0.7247 | test_loss_sum=9.8177 test_loss_step=0.7277 test_acc=0.8538 | lr=0.000581
epoch 280 | train_loss=20.1388 train_acc=0.7335 | test_loss_sum=10.0893 test_loss_step=0.7275 test_acc=0.8488 | lr=0.000581
epoch 281 | train_loss=20.4445 train_acc=0.7247 | test_loss_sum=10.4632 test_loss_step=0.7217 test_acc=0.8528 | lr=0.000523
epoch 282 | train_loss=20.0089 train_acc=0.7314 | test_loss_sum=10.0002 test_loss_step=0.7282 test_acc=0.8538 | lr=0.000523
epoch 283 | train_loss=19.5041 train_acc=0.7322 | test_loss_sum=10.2311 test_loss_step=0.7259 test_acc=0.8538 | lr=0.000523
epoch 284 | train_loss=19.6503 train_acc=0.7386 | test_loss_sum=10.3848 test_loss_step=0.7283 test_acc=0.8498 | lr=0.000523
epoch 285 | train_loss=18.9218 train_acc=0.7301 | test_loss_sum=11.1404 test_loss_step=0.7325 test_acc=0.8409 | lr=0.000523
epoch 286 | train_loss=20.0128 train_acc=0.7312 | test_loss_sum=10.1723 test_loss_step=0.7207 test_acc=0.8478 | lr=0.000523
epoch 287 | train_loss=20.0177 train_acc=0.7317 | test_loss_sum=10.2990 test_loss_step=0.7187 test_acc=0.8498 | lr=0.000523
epoch 288 | train_loss=19.8392 train_acc=0.7270 | test_loss_sum=9.7536 test_loss_step=0.7210 test_acc=0.8508 | lr=0.000523
epoch 289 | train_loss=19.0548 train_acc=0.7363 | test_loss_sum=10.3071 test_loss_step=0.7236 test_acc=0.8518 | lr=0.000523

epoch 290 | train_loss=20.4137 train_acc=0.7276 | test_loss_sum=10.5950 test_loss_step=0.7254 test_acc=0.8488 | lr=0.000523
epoch 291 | train_loss=19.5568 train_acc=0.7299 | test_loss_sum=9.8755 test_loss_step=0.7221 test_acc=0.8518 | lr=0.000471
epoch 292 | train_loss=19.3178 train_acc=0.7366 | test_loss_sum=10.3867 test_loss_step=0.7211 test_acc=0.8498 | lr=0.000471
epoch 293 | train_loss=18.7859 train_acc=0.7332 | test_loss_sum=10.0036 test_loss_step=0.7197 test_acc=0.8557 | lr=0.000471
epoch 294 | train_loss=19.8168 train_acc=0.7281 | test_loss_sum=9.9888 test_loss_step=0.7193 test_acc=0.8547 | lr=0.000471
epoch 295 | train_loss=19.8437 train_acc=0.7314 | test_loss_sum=9.7584 test_loss_step=0.7199 test_acc=0.8597 | lr=0.000471
epoch 296 | train_loss=20.2228 train_acc=0.7343 | test_loss_sum=9.9837 test_loss_step=0.7154 test_acc=0.8577 | lr=0.000471
epoch 297 | train_loss=19.7059 train_acc=0.7420 | test_loss_sum=10.3734 test_loss_step=0.7133 test_acc=0.8508 | lr=0.000471
epoch 298 | train_loss=19.7589 train_acc=0.7227 | test_loss_sum=9.3935 test_loss_step=0.7146 test_acc=0.8617 | lr=0.000471
epoch 299 | train_loss=19.5691 train_acc=0.7402 | test_loss_sum=10.0701 test_loss_step=0.7125 test_acc=0.8538 | lr=0.000471
epoch 300 | train_loss=20.2705 train_acc=0.7221 | test_loss_sum=9.9567 test_loss_step=0.7123 test_acc=0.8557 | lr=0.000471
epoch 301 | train_loss=20.0719 train_acc=0.7314 | test_loss_sum=9.9747 test_loss_step=0.7143 test_acc=0.8557 | lr=0.000424
epoch 302 | train_loss=20.7528 train_acc=0.7281 | test_loss_sum=10.0754 test_loss_step=0.7076 test_acc=0.8567 | lr=0.000424
epoch 303 | train_loss=20.2577 train_acc=0.7265 | test_loss_sum=9.7183 test_loss_step=0.7084 test_acc=0.8567 | lr=0.000424
epoch 304 | train_loss=20.3565 train_acc=0.7250 | test_loss_sum=10.0552 test_loss_step=0.7047 test_acc=0.8518 | lr=0.000424
epoch 305 | train_loss=19.9808 train_acc=0.7368 | test_loss_sum=9.6386 test_loss_step=0.7060 test_acc=0.8597 | lr=0.000424
epoch 306 | train_loss=20.4526 train_acc=0.7247 | test_loss_sum=9.7451 test_loss_step=0.7048 test_acc=0.8557 | lr=0.000424
epoch 307 | train_loss=20.4203 train_acc=0.7216 | test_loss_sum=9.9425 test_loss_step=0.7062 test_acc=0.8538 | lr=0.000424
epoch 308 | train_loss=19.8242 train_acc=0.7392 | test_loss_sum=10.2266 test_loss_step=0.7081 test_acc=0.8557 | lr=0.000424
epoch 309 | train_loss=20.2912 train_acc=0.7309 | test_loss_sum=10.2205 test_loss_step=0.7066 test_acc=0.8557 | lr=0.000424
epoch 310 | train_loss=19.6260 train_acc=0.7270 | test_loss_sum=9.4455 test_loss_step=0.7040 test_acc=0.8626 | lr=0.000424
epoch 311 | train_loss=18.1553 train_acc=0.7397 | test_loss_sum=9.6172 test_loss_step=0.7056 test_acc=0.8587 | lr=0.000382
epoch 312 | train_loss=20.9175 train_acc=0.7325 | test_loss_sum=9.5475 test_loss_step=0.7058 test_acc=0.8567 | lr=0.000382
epoch 313 | train_loss=19.1637 train_acc=0.7348 | test_loss_sum=9.2486 test_loss_step=0.7088 test_acc=0.8617 | lr=0.000382
epoch 314 | train_loss=20.3468 train_acc=0.7332 | test_loss_sum=9.6514 test_loss_step=0.7081 test_acc=0.8567 | lr=0.000382
epoch 315 | train_loss=18.8092 train_acc=0.7276 | test_loss_sum=9.6181 test_loss_step=0.7037 test_acc=0.8567 | lr=0.000382
epoch 316 | train_loss=19.4463 train_acc=0.7425 | test_loss_sum=9.5560 test_loss_step=0.7031 test_acc=0.8557 | lr=0.000382
epoch 317 | train_loss=19.8767 train_acc=0.7291 | test_loss_sum=9.3983 test_loss_step=0.7013 test_acc=0.8587 | lr=0.000382

epoch 318 | train_loss=20.1772 train_acc=0.7263 | test_loss_sum=10.0007 test_loss_step=0.7017 test_acc=0.8498 | lr=0.000382
epoch 319 | train_loss=19.0057 train_acc=0.7430 | test_loss_sum=9.2714 test_loss_step=0.7040 test_acc=0.8587 | lr=0.000382

epoch 320 | train_loss=19.0203 train_acc=0.7405 | test_loss_sum=9.5841 test_loss_step=0.7096 test_acc=0.8538 | lr=0.000382
epoch 321 | train_loss=19.7057 train_acc=0.7363 | test_loss_sum=9.7681 test_loss_step=0.7088 test_acc=0.8547 | lr=0.000343
epoch 322 | train_loss=18.3816 train_acc=0.7477 | test_loss_sum=9.5683 test_loss_step=0.7006 test_acc=0.8597 | lr=0.000343
epoch 323 | train_loss=20.7187 train_acc=0.7288 | test_loss_sum=9.9228 test_loss_step=0.7008 test_acc=0.8547 | lr=0.000343
epoch 324 | train_loss=20.0290 train_acc=0.7319 | test_loss_sum=9.7543 test_loss_step=0.6992 test_acc=0.8626 | lr=0.000343
epoch 325 | train_loss=20.1332 train_acc=0.7335 | test_loss_sum=9.7974 test_loss_step=0.7034 test_acc=0.8567 | lr=0.000343
epoch 326 | train_loss=19.2816 train_acc=0.7301 | test_loss_sum=9.8954 test_loss_step=0.6995 test_acc=0.8538 | lr=0.000343
epoch 327 | train_loss=20.3961 train_acc=0.7296 | test_loss_sum=9.8719 test_loss_step=0.7030 test_acc=0.8518 | lr=0.000343
epoch 328 | train_loss=18.9621 train_acc=0.7335 | test_loss_sum=9.5692 test_loss_step=0.6969 test_acc=0.8557 | lr=0.000343
epoch 329 | train_loss=19.4424 train_acc=0.7361 | test_loss_sum=9.2207 test_loss_step=0.6972 test_acc=0.8577 | lr=0.000343
epoch 330 | train_loss=20.5664 train_acc=0.7273 | test_loss_sum=10.5365 test_loss_step=0.7023 test_acc=0.8468 | lr=0.000343
epoch 331 | train_loss=20.4129 train_acc=0.7312 | test_loss_sum=9.9106 test_loss_step=0.7025 test_acc=0.8538 | lr=0.000309
epoch 332 | train_loss=18.6737 train_acc=0.7392 | test_loss_sum=9.6764 test_loss_step=0.7005 test_acc=0.8547 | lr=0.000309
epoch 333 | train_loss=19.9169 train_acc=0.7327 | test_loss_sum=9.8618 test_loss_step=0.7026 test_acc=0.8518 | lr=0.000309
epoch 334 | train_loss=19.4333 train_acc=0.7405 | test_loss_sum=9.8931 test_loss_step=0.7051 test_acc=0.8498 | lr=0.000309

epoch 335 | train_loss=19.4303 train_acc=0.7374 | test_loss_sum=10.2709 test_loss_step=0.7034 test_acc=0.8538 | lr=0.000309
epoch 336 | train_loss=20.0370 train_acc=0.7294 | test_loss_sum=9.6616 test_loss_step=0.7011 test_acc=0.8528 | lr=0.000309
epoch 337 | train_loss=19.5051 train_acc=0.7278 | test_loss_sum=10.0071 test_loss_step=0.7035 test_acc=0.8508 | lr=0.000309
epoch 338 | train_loss=19.8713 train_acc=0.7337 | test_loss_sum=9.6941 test_loss_step=0.7020 test_acc=0.8597 | lr=0.000309
epoch 339 | train_loss=19.6872 train_acc=0.7461 | test_loss_sum=10.1132 test_loss_step=0.6993 test_acc=0.8528 | lr=0.000309
epoch 340 | train_loss=19.2404 train_acc=0.7433 | test_loss_sum=9.7752 test_loss_step=0.7019 test_acc=0.8597 | lr=0.000309
epoch 341 | train_loss=19.1292 train_acc=0.7379 | test_loss_sum=9.6481 test_loss_step=0.7037 test_acc=0.8617 | lr=0.000278
epoch 342 | train_loss=19.7539 train_acc=0.7366 | test_loss_sum=9.5833 test_loss_step=0.7010 test_acc=0.8587 | lr=0.000278
epoch 343 | train_loss=18.0120 train_acc=0.7376 | test_loss_sum=9.8137 test_loss_step=0.7050 test_acc=0.8577 | lr=0.000278
epoch 344 | train_loss=21.3517 train_acc=0.7198 | test_loss_sum=10.0100 test_loss_step=0.7000 test_acc=0.8587 | lr=0.000278
epoch 345 | train_loss=18.8473 train_acc=0.7374 | test_loss_sum=9.7574 test_loss_step=0.7026 test_acc=0.8626 | lr=0.000278
epoch 346 | train_loss=20.2022 train_acc=0.7314 | test_loss_sum=9.9674 test_loss_step=0.7037 test_acc=0.8607 | lr=0.000278
epoch 347 | train_loss=19.3944 train_acc=0.7345 | test_loss_sum=9.9357 test_loss_step=0.7058 test_acc=0.8567 | lr=0.000278
epoch 348 | train_loss=19.3796 train_acc=0.7392 | test_loss_sum=10.1404 test_loss_step=0.7030 test_acc=0.8607 | lr=0.000278
epoch 349 | train_loss=19.2650 train_acc=0.7345 | test_loss_sum=10.0636 test_loss_step=0.7058 test_acc=0.8547 | lr=0.000278
epoch 350 | train_loss=19.6227 train_acc=0.7307 | test_loss_sum=10.0487 test_loss_step=0.7034 test_acc=0.8508 | lr=0.000278
epoch 351 | train_loss=19.1400 train_acc=0.7381 | test_loss_sum=10.1380 test_loss_step=0.7041 test_acc=0.8538 | lr=0.000250
epoch 352 | train_loss=20.0648 train_acc=0.7348 | test_loss_sum=10.1083 test_loss_step=0.7075 test_acc=0.8587 | lr=0.000250
epoch 353 | train_loss=20.1065 train_acc=0.7286 | test_loss_sum=10.3170 test_loss_step=0.7072 test_acc=0.8498 | lr=0.000250
epoch 354 | train_loss=19.8697 train_acc=0.7322 | test_loss_sum=10.4121 test_loss_step=0.7050 test_acc=0.8528 | lr=0.000250
epoch 355 | train_loss=19.2105 train_acc=0.7340 | test_loss_sum=10.2256 test_loss_step=0.7031 test_acc=0.8538 | lr=0.000250
epoch 356 | train_loss=19.9192 train_acc=0.7405 | test_loss_sum=10.3893 test_loss_step=0.7021 test_acc=0.8518 | lr=0.000250
epoch 357 | train_loss=20.2889 train_acc=0.7345 | test_loss_sum=10.0647 test_loss_step=0.7027 test_acc=0.8538 | lr=0.000250
epoch 358 | train_loss=19.4555 train_acc=0.7350 | test_loss_sum=10.1523 test_loss_step=0.7016 test_acc=0.8518 | lr=0.000250
epoch 359 | train_loss=20.1404 train_acc=0.7345 | test_loss_sum=10.1271 test_loss_step=0.7062 test_acc=0.8508 | lr=0.000250
epoch 360 | train_loss=19.2520 train_acc=0.7322 | test_loss_sum=10.2258 test_loss_step=0.7090 test_acc=0.8508 | lr=0.000250
epoch 361 | train_loss=20.2447 train_acc=0.7322 | test_loss_sum=9.9606 test_loss_step=0.7099 test_acc=0.8538 | lr=0.000225
epoch 362 | train_loss=18.9422 train_acc=0.7314 | test_loss_sum=10.2623 test_loss_step=0.7051 test_acc=0.8468 | lr=0.000225
epoch 363 | train_loss=21.0852 train_acc=0.7307 | test_loss_sum=9.7662 test_loss_step=0.7069 test_acc=0.8557 | lr=0.000225
epoch 364 | train_loss=20.1415 train_acc=0.7314 | test_loss_sum=10.0375 test_loss_step=0.7080 test_acc=0.8577 | lr=0.000225
epoch 365 | train_loss=19.4423 train_acc=0.7361 | test_loss_sum=10.0323 test_loss_step=0.7047 test_acc=0.8518 | lr=0.000225
epoch 366 | train_loss=18.5640 train_acc=0.7446 | test_loss_sum=10.0981 test_loss_step=0.7064 test_acc=0.8567 | lr=0.000225
epoch 367 | train_loss=18.8894 train_acc=0.7436 | test_loss_sum=10.1507 test_loss_step=0.7047 test_acc=0.8557 | lr=0.000225
epoch 368 | train_loss=19.1409 train_acc=0.7381 | test_loss_sum=9.9649 test_loss_step=0.7042 test_acc=0.8518 | lr=0.000225
epoch 369 | train_loss=19.1139 train_acc=0.7353 | test_loss_sum=10.2706 test_loss_step=0.7049 test_acc=0.8538 | lr=0.000225
epoch 370 | train_loss=20.0627 train_acc=0.7368 | test_loss_sum=9.9013 test_loss_step=0.7045 test_acc=0.8567 | lr=0.000225
epoch 371 | train_loss=18.8145 train_acc=0.7448 | test_loss_sum=9.8197 test_loss_step=0.7057 test_acc=0.8567 | lr=0.000203
epoch 372 | train_loss=18.9874 train_acc=0.7366 | test_loss_sum=10.1920 test_loss_step=0.7053 test_acc=0.8538 | lr=0.000203
epoch 373 | train_loss=19.6752 train_acc=0.7353 | test_loss_sum=9.9753 test_loss_step=0.7069 test_acc=0.8557 | lr=0.000203
epoch 374 | train_loss=20.2075 train_acc=0.7268 | test_loss_sum=10.2677 test_loss_step=0.7039 test_acc=0.8547 | lr=0.000203
epoch 375 | train_loss=20.5151 train_acc=0.7257 | test_loss_sum=10.0720 test_loss_step=0.7046 test_acc=0.8617 | lr=0.000203
epoch 376 | train_loss=18.5277 train_acc=0.7448 | test_loss_sum=10.0146 test_loss_step=0.7069 test_acc=0.8597 | lr=0.000203
epoch 377 | train_loss=19.5231 train_acc=0.7402 | test_loss_sum=10.1339 test_loss_step=0.7086 test_acc=0.8607 | lr=0.000203
epoch 378 | train_loss=18.6429 train_acc=0.7459 | test_loss_sum=10.2150 test_loss_step=0.7050 test_acc=0.8597 | lr=0.000203
epoch 379 | train_loss=19.5714 train_acc=0.7425 | test_loss_sum=10.1191 test_loss_step=0.7065 test_acc=0.8577 | lr=0.000203
epoch 380 | train_loss=20.2607 train_acc=0.7335 | test_loss_sum=10.1183 test_loss_step=0.7089 test_acc=0.8587 | lr=0.000203
epoch 381 | train_loss=18.8334 train_acc=0.7371 | test_loss_sum=10.5566 test_loss_step=0.7087 test_acc=0.8557 | lr=0.000182
epoch 382 | train_loss=19.3143 train_acc=0.7407 | test_loss_sum=10.3078 test_loss_step=0.7097 test_acc=0.8597 | lr=0.000182
epoch 383 | train_loss=18.7413 train_acc=0.7430 | test_loss_sum=10.4464 test_loss_step=0.7110 test_acc=0.8547 | lr=0.000182
epoch 384 | train_loss=19.1364 train_acc=0.7397 | test_loss_sum=10.4320 test_loss_step=0.7082 test_acc=0.8557 | lr=0.000182
epoch 385 | train_loss=20.6475 train_acc=0.7322 | test_loss_sum=10.3748 test_loss_step=0.7076 test_acc=0.8567 | lr=0.000182
epoch 386 | train_loss=19.6353 train_acc=0.7343 | test_loss_sum=10.3268 test_loss_step=0.7061 test_acc=0.8587 | lr=0.000182
epoch 387 | train_loss=19.3903 train_acc=0.7327 | test_loss_sum=10.1325 test_loss_step=0.7039 test_acc=0.8557 | lr=0.000182
epoch 388 | train_loss=20.2203 train_acc=0.7294 | test_loss_sum=10.1417 test_loss_step=0.7026 test_acc=0.8587 | lr=0.000182
epoch 389 | train_loss=20.2852 train_acc=0.7299 | test_loss_sum=9.8915 test_loss_step=0.7036 test_acc=0.8607 | lr=0.000182
epoch 390 | train_loss=18.4847 train_acc=0.7376 | test_loss_sum=10.1637 test_loss_step=0.7047 test_acc=0.8587 | lr=0.000182
epoch 391 | train_loss=20.1068 train_acc=0.7257 | test_loss_sum=10.0080 test_loss_step=0.7022 test_acc=0.8597 | lr=0.000164
epoch 392 | train_loss=19.1532 train_acc=0.7423 | test_loss_sum=10.0008 test_loss_step=0.7037 test_acc=0.8607 | lr=0.000164
epoch 393 | train_loss=19.3363 train_acc=0.7384 | test_loss_sum=10.0787 test_loss_step=0.7040 test_acc=0.8557 | lr=0.000164
epoch 394 | train_loss=19.4149 train_acc=0.7397 | test_loss_sum=10.2484 test_loss_step=0.7019 test_acc=0.8577 | lr=0.000164
epoch 395 | train_loss=19.1822 train_acc=0.7456 | test_loss_sum=10.0037 test_loss_step=0.7017 test_acc=0.8597 | lr=0.000164
epoch 396 | train_loss=18.7047 train_acc=0.7454 | test_loss_sum=9.9272 test_loss_step=0.6986 test_acc=0.8617 | lr=0.000164
epoch 397 | train_loss=19.3648 train_acc=0.7417 | test_loss_sum=10.2669 test_loss_step=0.6995 test_acc=0.8577 | lr=0.000164
epoch 398 | train_loss=18.6951 train_acc=0.7469 | test_loss_sum=10.0270 test_loss_step=0.6990 test_acc=0.8577 | lr=0.000164
epoch 399 | train_loss=20.6923 train_acc=0.7374 | test_loss_sum=10.4453 test_loss_step=0.7025 test_acc=0.8567 | lr=0.000164
epoch 400 | train_loss=20.5779 train_acc=0.7330 | test_loss_sum=10.2894 test_loss_step=0.7010 test_acc=0.8547 | lr=0.000164
epoch 401 | train_loss=18.6555 train_acc=0.7464 | test_loss_sum=10.3204 test_loss_step=0.6998 test_acc=0.8567 | lr=0.000148
epoch 402 | train_loss=19.5018 train_acc=0.7345 | test_loss_sum=10.0220 test_loss_step=0.6999 test_acc=0.8577 | lr=0.000148
epoch 403 | train_loss=20.2416 train_acc=0.7366 | test_loss_sum=10.2060 test_loss_step=0.7026 test_acc=0.8547 | lr=0.000148
epoch 404 | train_loss=19.2537 train_acc=0.7335 | test_loss_sum=10.3152 test_loss_step=0.7026 test_acc=0.8557 | lr=0.000148
epoch 405 | train_loss=19.9440 train_acc=0.7399 | test_loss_sum=10.1890 test_loss_step=0.7023 test_acc=0.8538 | lr=0.000148
epoch 406 | train_loss=19.0434 train_acc=0.7441 | test_loss_sum=10.1190 test_loss_step=0.7018 test_acc=0.8538 | lr=0.000148
epoch 407 | train_loss=19.2994 train_acc=0.7405 | test_loss_sum=10.2548 test_loss_step=0.7011 test_acc=0.8547 | lr=0.000148
epoch 408 | train_loss=19.3705 train_acc=0.7386 | test_loss_sum=10.4745 test_loss_step=0.7028 test_acc=0.8547 | lr=0.000148
epoch 409 | train_loss=19.7160 train_acc=0.7363 | test_loss_sum=10.0571 test_loss_step=0.7028 test_acc=0.8577 | lr=0.000148
epoch 410 | train_loss=19.6439 train_acc=0.7451 | test_loss_sum=10.0036 test_loss_step=0.7015 test_acc=0.8587 | lr=0.000148
epoch 411 | train_loss=20.2170 train_acc=0.7366 | test_loss_sum=10.1298 test_loss_step=0.7005 test_acc=0.8557 | lr=0.000133
epoch 412 | train_loss=19.3258 train_acc=0.7345 | test_loss_sum=9.9184 test_loss_step=0.7038 test_acc=0.8567 | lr=0.000133
epoch 413 | train_loss=19.4780 train_acc=0.7430 | test_loss_sum=10.1261 test_loss_step=0.7019 test_acc=0.8538 | lr=0.000133
epoch 414 | train_loss=19.0775 train_acc=0.7454 | test_loss_sum=10.0301 test_loss_step=0.7021 test_acc=0.8557 | lr=0.000133
epoch 415 | train_loss=18.0502 train_acc=0.7405 | test_loss_sum=10.2040 test_loss_step=0.7018 test_acc=0.8567 | lr=0.000133
epoch 416 | train_loss=20.0851 train_acc=0.7356 | test_loss_sum=10.1550 test_loss_step=0.6991 test_acc=0.8538 | lr=0.000133
epoch 417 | train_loss=19.5992 train_acc=0.7317 | test_loss_sum=10.0905 test_loss_step=0.7026 test_acc=0.8567 | lr=0.000133
epoch 418 | train_loss=19.2229 train_acc=0.7420 | test_loss_sum=10.3011 test_loss_step=0.6997 test_acc=0.8557 | lr=0.000133
epoch 419 | train_loss=19.6564 train_acc=0.7368 | test_loss_sum=10.1951 test_loss_step=0.7026 test_acc=0.8538 | lr=0.000133
epoch 420 | train_loss=19.4299 train_acc=0.7433 | test_loss_sum=10.1558 test_loss_step=0.7030 test_acc=0.8528 | lr=0.000133
epoch 421 | train_loss=18.8977 train_acc=0.7415 | test_loss_sum=10.3650 test_loss_step=0.7043 test_acc=0.8557 | lr=0.000120
epoch 422 | train_loss=19.9790 train_acc=0.7353 | test_loss_sum=10.1228 test_loss_step=0.7010 test_acc=0.8557 | lr=0.000120
epoch 423 | train_loss=18.1598 train_acc=0.7448 | test_loss_sum=10.2804 test_loss_step=0.7025 test_acc=0.8567 | lr=0.000120
epoch 424 | train_loss=18.5936 train_acc=0.7466 | test_loss_sum=10.3695 test_loss_step=0.7005 test_acc=0.8538 | lr=0.000120
epoch 425 | train_loss=19.8320 train_acc=0.7379 | test_loss_sum=10.0851 test_loss_step=0.7028 test_acc=0.8577 | lr=0.000120
epoch 426 | train_loss=20.2186 train_acc=0.7394 | test_loss_sum=10.2340 test_loss_step=0.7002 test_acc=0.8567 | lr=0.000120
epoch 427 | train_loss=18.3417 train_acc=0.7397 | test_loss_sum=10.0643 test_loss_step=0.7016 test_acc=0.8567 | lr=0.000120
epoch 428 | train_loss=18.9177 train_acc=0.7430 | test_loss_sum=10.1473 test_loss_step=0.7005 test_acc=0.8567 | lr=0.000120
epoch 429 | train_loss=19.3023 train_acc=0.7366 | test_loss_sum=10.2572 test_loss_step=0.7010 test_acc=0.8567 | lr=0.000120
epoch 430 | train_loss=18.7475 train_acc=0.7425 | test_loss_sum=10.2470 test_loss_step=0.7009 test_acc=0.8547 | lr=0.000120
epoch 431 | train_loss=19.2844 train_acc=0.7376 | test_loss_sum=10.1317 test_loss_step=0.7002 test_acc=0.8567 | lr=0.000108
epoch 432 | train_loss=18.9747 train_acc=0.7466 | test_loss_sum=10.0207 test_loss_step=0.6991 test_acc=0.8597 | lr=0.000108
epoch 433 | train_loss=19.5056 train_acc=0.7353 | test_loss_sum=10.1047 test_loss_step=0.6999 test_acc=0.8547 | lr=0.000108
epoch 434 | train_loss=19.3795 train_acc=0.7386 | test_loss_sum=10.1516 test_loss_step=0.6983 test_acc=0.8597 | lr=0.000108
epoch 435 | train_loss=19.0986 train_acc=0.7420 | test_loss_sum=10.0618 test_loss_step=0.7000 test_acc=0.8567 | lr=0.000108
epoch 436 | train_loss=19.3523 train_acc=0.7412 | test_loss_sum=10.1851 test_loss_step=0.6989 test_acc=0.8577 | lr=0.000108
epoch 437 | train_loss=20.0467 train_acc=0.7358 | test_loss_sum=10.0413 test_loss_step=0.7001 test_acc=0.8547 | lr=0.000108
epoch 438 | train_loss=20.0435 train_acc=0.7345 | test_loss_sum=10.3311 test_loss_step=0.6992 test_acc=0.8567 | lr=0.000108
epoch 439 | train_loss=19.7295 train_acc=0.7381 | test_loss_sum=10.0822 test_loss_step=0.6992 test_acc=0.8607 | lr=0.000108
epoch 440 | train_loss=18.8865 train_acc=0.7392 | test_loss_sum=10.1341 test_loss_step=0.6991 test_acc=0.8577 | lr=0.000108
epoch 441 | train_loss=18.9488 train_acc=0.7443 | test_loss_sum=10.0779 test_loss_step=0.6994 test_acc=0.8587 | lr=0.000097
epoch 442 | train_loss=18.8673 train_acc=0.7446 | test_loss_sum=10.0900 test_loss_step=0.6987 test_acc=0.8607 | lr=0.000097
epoch 443 | train_loss=20.3129 train_acc=0.7327 | test_loss_sum=10.2041 test_loss_step=0.6983 test_acc=0.8557 | lr=0.000097
epoch 444 | train_loss=19.1630 train_acc=0.7399 | test_loss_sum=10.2064 test_loss_step=0.6995 test_acc=0.8587 | lr=0.000097
epoch 445 | train_loss=19.2400 train_acc=0.7492 | test_loss_sum=10.0747 test_loss_step=0.6984 test_acc=0.8577 | lr=0.000097
epoch 446 | train_loss=19.9791 train_acc=0.7270 | test_loss_sum=9.9961 test_loss_step=0.6980 test_acc=0.8597 | lr=0.000097
epoch 447 | train_loss=19.5585 train_acc=0.7402 | test_loss_sum=10.0172 test_loss_step=0.6982 test_acc=0.8597 | lr=0.000097
epoch 448 | train_loss=17.8298 train_acc=0.7451 | test_loss_sum=9.9443 test_loss_step=0.6981 test_acc=0.8666 | lr=0.000097
epoch 449 | train_loss=19.2453 train_acc=0.7438 | test_loss_sum=9.9653 test_loss_step=0.6988 test_acc=0.8607 | lr=0.000097
epoch 450 | train_loss=19.1543 train_acc=0.7477 | test_loss_sum=10.4069 test_loss_step=0.6983 test_acc=0.8577 | lr=0.000097
epoch 451 | train_loss=19.2499 train_acc=0.7469 | test_loss_sum=10.2480 test_loss_step=0.7016 test_acc=0.8607 | lr=0.000087
epoch 452 | train_loss=19.7885 train_acc=0.7405 | test_loss_sum=10.3102 test_loss_step=0.6995 test_acc=0.8607 | lr=0.000087
epoch 453 | train_loss=19.4464 train_acc=0.7296 | test_loss_sum=10.3638 test_loss_step=0.6984 test_acc=0.8557 | lr=0.000087
epoch 454 | train_loss=18.6305 train_acc=0.7466 | test_loss_sum=10.2154 test_loss_step=0.6981 test_acc=0.8557 | lr=0.000087
epoch 455 | train_loss=17.9297 train_acc=0.7492 | test_loss_sum=10.1430 test_loss_step=0.6974 test_acc=0.8587 | lr=0.000087
epoch 456 | train_loss=19.3920 train_acc=0.7363 | test_loss_sum=10.2570 test_loss_step=0.6963 test_acc=0.8557 | lr=0.000087
epoch 457 | train_loss=19.3182 train_acc=0.7490 | test_loss_sum=10.1630 test_loss_step=0.6963 test_acc=0.8577 | lr=0.000087
epoch 458 | train_loss=20.0263 train_acc=0.7260 | test_loss_sum=10.4016 test_loss_step=0.6946 test_acc=0.8587 | lr=0.000087
epoch 459 | train_loss=20.2935 train_acc=0.7412 | test_loss_sum=10.1220 test_loss_step=0.6951 test_acc=0.8636 | lr=0.000087
epoch 460 | train_loss=19.1841 train_acc=0.7477 | test_loss_sum=10.2491 test_loss_step=0.6959 test_acc=0.8577 | lr=0.000087
epoch 461 | train_loss=17.3765 train_acc=0.7536 | test_loss_sum=10.1890 test_loss_step=0.6949 test_acc=0.8577 | lr=0.000079
epoch 462 | train_loss=19.8833 train_acc=0.7379 | test_loss_sum=10.1296 test_loss_step=0.6927 test_acc=0.8597 | lr=0.000079
epoch 463 | train_loss=20.3921 train_acc=0.7296 | test_loss_sum=9.9461 test_loss_step=0.6957 test_acc=0.8577 | lr=0.000079
epoch 464 | train_loss=19.4552 train_acc=0.7415 | test_loss_sum=9.9832 test_loss_step=0.6961 test_acc=0.8557 | lr=0.000079
epoch 465 | train_loss=18.7123 train_acc=0.7412 | test_loss_sum=10.1019 test_loss_step=0.6974 test_acc=0.8557 | lr=0.000079
epoch 466 | train_loss=19.3465 train_acc=0.7366 | test_loss_sum=10.0922 test_loss_step=0.6987 test_acc=0.8567 | lr=0.000079
epoch 467 | train_loss=18.6577 train_acc=0.7402 | test_loss_sum=10.0508 test_loss_step=0.6971 test_acc=0.8567 | lr=0.000079
epoch 468 | train_loss=18.7018 train_acc=0.7539 | test_loss_sum=10.1170 test_loss_step=0.6974 test_acc=0.8587 | lr=0.000079
epoch 469 | train_loss=19.0132 train_acc=0.7412 | test_loss_sum=10.1776 test_loss_step=0.6971 test_acc=0.8577 | lr=0.000079
epoch 470 | train_loss=19.0569 train_acc=0.7381 | test_loss_sum=9.9661 test_loss_step=0.6975 test_acc=0.8567 | lr=0.000079
epoch 471 | train_loss=18.9217 train_acc=0.7464 | test_loss_sum=9.9931 test_loss_step=0.6978 test_acc=0.8557 | lr=0.000071
epoch 472 | train_loss=18.9529 train_acc=0.7451 | test_loss_sum=10.1034 test_loss_step=0.6975 test_acc=0.8547 | lr=0.000071
epoch 473 | train_loss=18.6523 train_acc=0.7415 | test_loss_sum=10.1917 test_loss_step=0.6956 test_acc=0.8577 | lr=0.000071
epoch 474 | train_loss=19.6499 train_acc=0.7469 | test_loss_sum=10.3503 test_loss_step=0.6943 test_acc=0.8567 | lr=0.000071
epoch 475 | train_loss=21.0830 train_acc=0.7327 | test_loss_sum=10.1551 test_loss_step=0.6961 test_acc=0.8597 | lr=0.000071
epoch 476 | train_loss=19.1673 train_acc=0.7368 | test_loss_sum=10.2276 test_loss_step=0.6950 test_acc=0.8587 | lr=0.000071
epoch 477 | train_loss=20.5277 train_acc=0.7314 | test_loss_sum=10.1058 test_loss_step=0.6958 test_acc=0.8587 | lr=0.000071
epoch 478 | train_loss=19.5002 train_acc=0.7407 | test_loss_sum=10.0740 test_loss_step=0.6960 test_acc=0.8567 | lr=0.000071
epoch 479 | train_loss=18.6881 train_acc=0.7461 | test_loss_sum=9.8611 test_loss_step=0.6958 test_acc=0.8617 | lr=0.000071
epoch 480 | train_loss=19.4194 train_acc=0.7405 | test_loss_sum=10.1873 test_loss_step=0.6945 test_acc=0.8587 | lr=0.000071
epoch 481 | train_loss=20.1017 train_acc=0.7448 | test_loss_sum=10.0177 test_loss_step=0.6955 test_acc=0.8587 | lr=0.000064
epoch 482 | train_loss=18.2978 train_acc=0.7446 | test_loss_sum=10.0889 test_loss_step=0.6945 test_acc=0.8607 | lr=0.000064
epoch 483 | train_loss=20.3749 train_acc=0.7376 | test_loss_sum=10.0039 test_loss_step=0.6943 test_acc=0.8587 | lr=0.000064
epoch 484 | train_loss=19.6292 train_acc=0.7425 | test_loss_sum=9.9762 test_loss_step=0.6949 test_acc=0.8617 | lr=0.000064
epoch 485 | train_loss=19.3740 train_acc=0.7417 | test_loss_sum=10.1701 test_loss_step=0.6949 test_acc=0.8567 | lr=0.000064
epoch 486 | train_loss=19.6554 train_acc=0.7330 | test_loss_sum=10.2099 test_loss_step=0.6946 test_acc=0.8587 | lr=0.000064
epoch 487 | train_loss=18.2984 train_acc=0.7508 | test_loss_sum=10.0941 test_loss_step=0.6941 test_acc=0.8597 | lr=0.000064
epoch 488 | train_loss=20.4862 train_acc=0.7397 | test_loss_sum=9.9246 test_loss_step=0.6946 test_acc=0.8587 | lr=0.000064
epoch 489 | train_loss=18.4809 train_acc=0.7477 | test_loss_sum=10.0460 test_loss_step=0.6956 test_acc=0.8557 | lr=0.000064
epoch 490 | train_loss=19.6575 train_acc=0.7410 | test_loss_sum=9.9691 test_loss_step=0.6934 test_acc=0.8597 | lr=0.000064
epoch 491 | train_loss=18.6491 train_acc=0.7482 | test_loss_sum=9.9651 test_loss_step=0.6935 test_acc=0.8607 | lr=0.000057
epoch 492 | train_loss=18.8115 train_acc=0.7459 | test_loss_sum=10.0257 test_loss_step=0.6934 test_acc=0.8597 | lr=0.000057
epoch 493 | train_loss=20.0258 train_acc=0.7397 | test_loss_sum=10.2767 test_loss_step=0.6952 test_acc=0.8547 | lr=0.000057
epoch 494 | train_loss=19.6521 train_acc=0.7325 | test_loss_sum=10.1200 test_loss_step=0.6960 test_acc=0.8597 | lr=0.000057
epoch 495 | train_loss=19.6021 train_acc=0.7454 | test_loss_sum=9.9633 test_loss_step=0.6956 test_acc=0.8587 | lr=0.000057
epoch 496 | train_loss=20.4273 train_acc=0.7389 | test_loss_sum=10.1325 test_loss_step=0.6949 test_acc=0.8567 | lr=0.000057
epoch 497 | train_loss=19.8693 train_acc=0.7340 | test_loss_sum=9.9643 test_loss_step=0.6934 test_acc=0.8626 | lr=0.000057
epoch 498 | train_loss=20.2928 train_acc=0.7407 | test_loss_sum=9.9922 test_loss_step=0.6944 test_acc=0.8587 | lr=0.000057
epoch 499 | train_loss=19.2954 train_acc=0.7485 | test_loss_sum=10.0544 test_loss_step=0.6944 test_acc=0.8577 | lr=0.000057
epoch 500 | train_loss=18.5185 train_acc=0.7417 | test_loss_sum=9.9944 test_loss_step=0.6926 test_acc=0.8597 | lr=0.000057
[output] metrics saved to '/root/autodl-tmp/runs/table_cmp/gesture_rlif/gesture_cola_rlif_metrics.json'.
