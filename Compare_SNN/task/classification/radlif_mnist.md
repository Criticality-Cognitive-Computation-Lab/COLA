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
(base) root@autodl-container-c5084a901c-f7f76c82:~/autodl-tmp/task# python classification/mnist.py \
  --preset official_benchmark \
  --model-type RadLIF \
  --scan-selection test \
  --gain-scan-strategy uniform \
  --gain-scan-min 0.5 \
  --gain-scan-max 20.0 \
  --gain-scan-points 25 \
  --no-lyapunov-expand-grid \
  --input-gain-mode fixed \
  --input-gain 40 \
  --lyapunov-mode voltage_only \
  --lyapunov-selection-mode voltage_only \
  --data-root "$SNN_DATA_ROOT" \
  --seed 42 \
  --output-dir /root/autodl-tmp/runs/table_cmp/nmnist_radlif
[init] N-MNIST RadLIF CoLA run (preset=official_benchmark):
       epochs=100 batch=128 hidden=128,128 lr=0.01 wd=0.0 input_gain=40.0(fixed) step=(10,0.9) gains=uniform(0.500~20.000,25) data_length=200 surrogate=boxcar update_mode=batch grad_reduction=sum scan_selection=test lyap_target=+0.0000 lyap_tol=0.01 lyap_batches=1 lyap_max_steps=0 lyap_warmup=32 lyap_expand=False factor=1.5 steps=8 gain_bounds=(0.5,20.0) expand_tol=0.02 expand_min_span=0.0 state_init=zero eval_state_init=same lyap_state_init=zero lyap_mode=voltage_only lyap_select=voltage_only init_ff_target_std=0.0 init_ff_start_layer=1 first_saccade_only=True val_source=test val_ratio=0.1
[split] explicit test-eval mode active; each epoch and gain scan are scored on test_acc, so results are selection-biased.
[scan] start | gains=[0.5, 1.3125, 2.125, 2.9375, 3.75, 4.5625, 5.375, 6.1875, 7.0, 7.8125, 8.625, 9.4375, 10.25, 11.0625, 11.875, 12.6875, 13.5, 14.3125, 15.125, 15.9375, 16.75, 17.5625, 18.375, 19.1875, 20.0] | scan_epochs=5 | selection=test target_lambda=+0.0000 | train=60000 | test=10000 | lyapunov=test:10000
[scan] gain=0.500 rec_scale=0.500 | lambda_init=-0.01308 lambda_post=-0.01108 | full_init=+0.31574 full_post=+0.33694 | volt_init=-0.01308 volt_post=-0.01108 | lyap_mode=voltage_only | test_acc=0.9225 | test_loss_sum=28.0897 test_loss_step=0.4041
[scan] gain=1.312 rec_scale=1.312 | lambda_init=-0.01306 lambda_post=-0.01233 | full_init=+0.31570 full_post=+0.33577 | volt_init=-0.01306 volt_post=-0.01233 | lyap_mode=voltage_only | test_acc=0.9208 | test_loss_sum=29.0803 test_loss_step=0.4038
[scan] gain=2.125 rec_scale=2.125 | lambda_init=-0.01303 lambda_post=-0.01240 | full_init=+0.31577 full_post=+0.33652 | volt_init=-0.01303 volt_post=-0.01240 | lyap_mode=voltage_only | test_acc=0.9185 | test_loss_sum=27.2763 test_loss_step=0.3946
[scan] gain=2.938 rec_scale=2.938 | lambda_init=-0.01294 lambda_post=-0.01172 | full_init=+0.31580 full_post=+0.33542 | volt_init=-0.01294 volt_post=-0.01172 | lyap_mode=voltage_only | test_acc=0.9210 | test_loss_sum=28.8549 test_loss_step=0.4032
[scan] gain=3.750 rec_scale=3.750 | lambda_init=-0.01288 lambda_post=-0.01207 | full_init=+0.31568 full_post=+0.33494 | volt_init=-0.01288 volt_post=-0.01207 | lyap_mode=voltage_only | test_acc=0.9163 | test_loss_sum=29.0046 test_loss_step=0.4056
[scan] gain=4.562 rec_scale=4.562 | lambda_init=-0.01288 lambda_post=-0.01116 | full_init=+0.31566 full_post=+0.33772 | volt_init=-0.01288 volt_post=-0.01116 | lyap_mode=voltage_only | test_acc=0.9207 | test_loss_sum=28.6307 test_loss_step=0.3973
[scan] gain=5.375 rec_scale=5.375 | lambda_init=-0.01279 lambda_post=-0.01256 | full_init=+0.31581 full_post=+0.33668 | volt_init=-0.01279 volt_post=-0.01256 | lyap_mode=voltage_only | test_acc=0.9186 | test_loss_sum=28.8052 test_loss_step=0.4067
[scan] gain=6.188 rec_scale=6.188 | lambda_init=-0.01253 lambda_post=-0.01466 | full_init=+0.31581 full_post=+0.33209 | volt_init=-0.01253 volt_post=-0.01466 | lyap_mode=voltage_only | test_acc=0.9064 | test_loss_sum=34.1589 test_loss_step=0.4339
[scan] gain=7.000 rec_scale=7.000 | lambda_init=-0.01253 lambda_post=-0.01320 | full_init=+0.31603 full_post=+0.32727 | volt_init=-0.01253 volt_post=-0.01320 | lyap_mode=voltage_only | test_acc=0.9153 | test_loss_sum=29.7747 test_loss_step=0.4186
[scan] gain=7.812 rec_scale=7.812 | lambda_init=-0.01234 lambda_post=-0.01302 | full_init=+0.31617 full_post=+0.33439 | volt_init=-0.01234 volt_post=-0.01302 | lyap_mode=voltage_only | test_acc=0.9234 | test_loss_sum=27.9920 test_loss_step=0.4077

[scan] gain=8.625 rec_scale=8.625 | lambda_init=-0.01215 lambda_post=-0.01315 | full_init=+0.31618 full_post=+0.33483 | volt_init=-0.01215 volt_post=-0.01315 | lyap_mode=voltage_only | test_acc=0.9106 | test_loss_sum=32.4679 test_loss_step=0.4367
[scan] gain=9.438 rec_scale=9.438 | lambda_init=-0.01180 lambda_post=-0.01193 | full_init=+0.31597 full_post=+0.33310 | volt_init=-0.01180 volt_post=-0.01193 | lyap_mode=voltage_only | test_acc=0.9107 | test_loss_sum=35.3189 test_loss_step=0.4390
[scan] gain=10.250 rec_scale=10.250 | lambda_init=-0.01156 lambda_post=-0.01317 | full_init=+0.31652 full_post=+0.33379 | volt_init=-0.01156 volt_post=-0.01317 | lyap_mode=voltage_only | test_acc=0.9149 | test_loss_sum=34.0812 test_loss_step=0.4326
[scan] gain=11.062 rec_scale=11.062 | lambda_init=-0.01132 lambda_post=-0.01061 | full_init=+0.31616 full_post=+0.33718 | volt_init=-0.01132 volt_post=-0.01061 | lyap_mode=voltage_only | test_acc=0.9111 | test_loss_sum=35.1798 test_loss_step=0.4431
[scan] gain=11.875 rec_scale=11.875 | lambda_init=-0.01083 lambda_post=-0.01277 | full_init=+0.31605 full_post=+0.33525 | volt_init=-0.01083 volt_post=-0.01277 | lyap_mode=voltage_only | test_acc=0.9100 | test_loss_sum=33.8789 test_loss_step=0.4426
[scan] gain=12.688 rec_scale=12.688 | lambda_init=-0.01062 lambda_post=-0.01185 | full_init=+0.31660 full_post=+0.33571 | volt_init=-0.01062 volt_post=-0.01185 | lyap_mode=voltage_only | test_acc=0.9102 | test_loss_sum=34.3340 test_loss_step=0.4498
[scan] gain=13.500 rec_scale=13.500 | lambda_init=-0.00992 lambda_post=-0.01154 | full_init=+0.31646 full_post=+0.33641 | volt_init=-0.00992 volt_post=-0.01154 | lyap_mode=voltage_only | test_acc=0.9145 | test_loss_sum=31.3732 test_loss_step=0.4346
[scan] gain=14.312 rec_scale=14.312 | lambda_init=-0.00923 lambda_post=-0.01262 | full_init=+0.31682 full_post=+0.33411 | volt_init=-0.00923 volt_post=-0.01262 | lyap_mode=voltage_only | test_acc=0.9114 | test_loss_sum=35.2808 test_loss_step=0.4521
[scan] gain=15.125 rec_scale=15.125 | lambda_init=-0.00844 lambda_post=-0.01116 | full_init=+0.31692 full_post=+0.33653 | volt_init=-0.00844 volt_post=-0.01116 | lyap_mode=voltage_only | test_acc=0.9072 | test_loss_sum=35.9345 test_loss_step=0.4658
[scan] gain=15.938 rec_scale=15.938 | lambda_init=-0.00779 lambda_post=-0.01316 | full_init=+0.31687 full_post=+0.33421 | volt_init=-0.00779 volt_post=-0.01316 | lyap_mode=voltage_only | test_acc=0.8982 | test_loss_sum=37.4592 test_loss_step=0.4797
[scan] gain=16.750 rec_scale=16.750 | lambda_init=-0.00647 lambda_post=-0.01374 | full_init=+0.31693 full_post=+0.32864 | volt_init=-0.00647 volt_post=-0.01374 | lyap_mode=voltage_only | test_acc=0.9029 | test_loss_sum=35.7368 test_loss_step=0.4770
[scan] gain=17.562 rec_scale=17.562 | lambda_init=-0.00534 lambda_post=-0.01257 | full_init=+0.31699 full_post=+0.32979 | volt_init=-0.00534 volt_post=-0.01257 | lyap_mode=voltage_only | test_acc=0.8972 | test_loss_sum=40.4868 test_loss_step=0.4908
[scan] gain=18.375 rec_scale=18.375 | lambda_init=-0.00393 lambda_post=-0.01401 | full_init=+0.31736 full_post=+0.33358 | volt_init=-0.00393 volt_post=-0.01401 | lyap_mode=voltage_only | test_acc=0.8966 | test_loss_sum=37.8722 test_loss_step=0.4858

[scan] gain=19.188 rec_scale=19.188 | lambda_init=-0.00199 lambda_post=-0.01540 | full_init=+0.31734 full_post=+0.31740 | volt_init=-0.00199 volt_post=-0.01540 | lyap_mode=voltage_only | test_acc=0.8960 | test_loss_sum=39.4856 test_loss_step=0.4978

[scan] gain=20.000 rec_scale=20.000 | lambda_init=+0.00213 lambda_post=-0.01345 | full_init=+0.31723 full_post=+0.32894 | volt_init=+0.00213 volt_post=-0.01345 | lyap_mode=voltage_only | test_acc=0.8968 | test_loss_sum=38.1282 test_loss_step=0.5007
[scan] selected_gain=7.812 selected_rec_scale=7.812 | selected_lambda_init=-0.01234 selected_lambda_post=-0.01302 | selected_full_init=+0.31617 selected_full_post=+0.33439 | selected_volt_init=-0.01234 selected_volt_post=-0.01302 | best_test_acc=0.9234 | best_test_loss_sum=27.9920 | selection_reason=candidate_key
[scan] critical target crossed near gain [19.188, 20.000] with lambda [-0.00199, +0.00213] | estimated_gain=19.575
[scan] near-critical best_test_acc=0.9145 at gain=13.500 (lambda=-0.00992) | overall_best_test_acc=0.9234 at gain=7.812 | delta=-0.0089
epoch 001 | train_loss=56.2788 train_acc=0.7640 | test_loss_sum=38.9720 test_loss_step=0.4876 test_acc=0.8918 | lr=0.010000
epoch 002 | train_loss=36.0279 train_acc=0.8974 | test_loss_sum=35.3879 test_loss_step=0.4634 test_acc=0.9007 | lr=0.010000
epoch 003 | train_loss=32.4861 train_acc=0.9066 | test_loss_sum=32.5804 test_loss_step=0.4300 test_acc=0.9153 | lr=0.010000
epoch 004 | train_loss=31.6098 train_acc=0.9089 | test_loss_sum=33.6172 test_loss_step=0.4561 test_acc=0.9046 | lr=0.010000
epoch 005 | train_loss=29.5411 train_acc=0.9148 | test_loss_sum=29.3531 test_loss_step=0.4190 test_acc=0.9168 | lr=0.010000
epoch 006 | train_loss=29.5964 train_acc=0.9145 | test_loss_sum=28.1517 test_loss_step=0.4184 test_acc=0.9164 | lr=0.010000
epoch 007 | train_loss=28.9519 train_acc=0.9159 | test_loss_sum=31.2899 test_loss_step=0.4195 test_acc=0.9155 | lr=0.010000

epoch 008 | train_loss=28.4827 train_acc=0.9160 | test_loss_sum=31.3401 test_loss_step=0.4320 test_acc=0.9101 | lr=0.010000
epoch 009 | train_loss=27.6663 train_acc=0.9184 | test_loss_sum=30.4860 test_loss_step=0.4298 test_acc=0.9131 | lr=0.010000

epoch 010 | train_loss=27.6632 train_acc=0.9176 | test_loss_sum=28.3880 test_loss_step=0.4162 test_acc=0.9127 | lr=0.010000
epoch 011 | train_loss=27.4707 train_acc=0.9194 | test_loss_sum=27.4884 test_loss_step=0.4005 test_acc=0.9191 | lr=0.009000
epoch 012 | train_loss=27.3234 train_acc=0.9198 | test_loss_sum=28.4418 test_loss_step=0.4100 test_acc=0.9149 | lr=0.009000
epoch 013 | train_loss=27.6662 train_acc=0.9195 | test_loss_sum=29.1606 test_loss_step=0.4173 test_acc=0.9180 | lr=0.009000
epoch 014 | train_loss=28.0215 train_acc=0.9170 | test_loss_sum=30.7512 test_loss_step=0.4128 test_acc=0.9164 | lr=0.009000
epoch 015 | train_loss=27.3842 train_acc=0.9208 | test_loss_sum=30.5968 test_loss_step=0.4267 test_acc=0.9124 | lr=0.009000
epoch 016 | train_loss=28.0947 train_acc=0.9187 | test_loss_sum=30.9444 test_loss_step=0.4266 test_acc=0.9136 | lr=0.009000
epoch 017 | train_loss=27.9850 train_acc=0.9187 | test_loss_sum=30.0010 test_loss_step=0.4212 test_acc=0.9189 | lr=0.009000
epoch 018 | train_loss=27.3264 train_acc=0.9211 | test_loss_sum=30.6204 test_loss_step=0.4183 test_acc=0.9160 | lr=0.009000
epoch 019 | train_loss=27.3120 train_acc=0.9200 | test_loss_sum=29.3590 test_loss_step=0.4281 test_acc=0.9138 | lr=0.009000
epoch 020 | train_loss=28.1649 train_acc=0.9167 | test_loss_sum=32.4991 test_loss_step=0.4313 test_acc=0.9131 | lr=0.009000
epoch 021 | train_loss=27.5289 train_acc=0.9203 | test_loss_sum=31.6043 test_loss_step=0.4237 test_acc=0.9139 | lr=0.008100
epoch 022 | train_loss=27.8831 train_acc=0.9192 | test_loss_sum=28.6450 test_loss_step=0.4177 test_acc=0.9191 | lr=0.008100
epoch 023 | train_loss=27.5264 train_acc=0.9202 | test_loss_sum=28.9560 test_loss_step=0.4179 test_acc=0.9163 | lr=0.008100
epoch 024 | train_loss=27.4822 train_acc=0.9200 | test_loss_sum=28.6677 test_loss_step=0.4288 test_acc=0.9167 | lr=0.008100
epoch 025 | train_loss=28.3717 train_acc=0.9180 | test_loss_sum=31.8843 test_loss_step=0.4440 test_acc=0.9057 | lr=0.008100
epoch 026 | train_loss=28.7487 train_acc=0.9158 | test_loss_sum=31.3717 test_loss_step=0.4280 test_acc=0.9151 | lr=0.008100
epoch 027 | train_loss=28.9209 train_acc=0.9144 | test_loss_sum=32.1782 test_loss_step=0.4356 test_acc=0.9122 | lr=0.008100
epoch 028 | train_loss=28.6026 train_acc=0.9173 | test_loss_sum=30.7591 test_loss_step=0.4340 test_acc=0.9143 | lr=0.008100
epoch 029 | train_loss=28.6782 train_acc=0.9166 | test_loss_sum=29.3639 test_loss_step=0.4225 test_acc=0.9143 | lr=0.008100
epoch 030 | train_loss=28.6878 train_acc=0.9175 | test_loss_sum=29.9330 test_loss_step=0.4423 test_acc=0.9132 | lr=0.008100
epoch 031 | train_loss=27.8087 train_acc=0.9201 | test_loss_sum=31.4409 test_loss_step=0.4317 test_acc=0.9137 | lr=0.007290
epoch 032 | train_loss=28.2502 train_acc=0.9170 | test_loss_sum=29.8981 test_loss_step=0.4421 test_acc=0.9128 | lr=0.007290
epoch 033 | train_loss=28.5342 train_acc=0.9151 | test_loss_sum=31.6640 test_loss_step=0.4487 test_acc=0.9109 | lr=0.007290
epoch 034 | train_loss=28.2058 train_acc=0.9154 | test_loss_sum=31.1666 test_loss_step=0.4562 test_acc=0.9137 | lr=0.007290
epoch 035 | train_loss=28.6865 train_acc=0.9154 | test_loss_sum=28.9718 test_loss_step=0.4486 test_acc=0.9146 | lr=0.007290
epoch 036 | train_loss=29.8685 train_acc=0.9116 | test_loss_sum=33.5318 test_loss_step=0.4406 test_acc=0.9150 | lr=0.007290
epoch 037 | train_loss=30.4775 train_acc=0.9099 | test_loss_sum=32.7130 test_loss_step=0.4516 test_acc=0.9116 | lr=0.007290
epoch 038 | train_loss=29.5456 train_acc=0.9118 | test_loss_sum=32.8963 test_loss_step=0.4388 test_acc=0.9147 | lr=0.007290
epoch 039 | train_loss=29.3688 train_acc=0.9120 | test_loss_sum=35.4837 test_loss_step=0.4598 test_acc=0.9091 | lr=0.007290
epoch 040 | train_loss=31.4028 train_acc=0.9097 | test_loss_sum=36.3844 test_loss_step=0.4642 test_acc=0.9060 | lr=0.007290
epoch 041 | train_loss=30.1230 train_acc=0.9116 | test_loss_sum=31.6825 test_loss_step=0.4556 test_acc=0.9110 | lr=0.006561
epoch 042 | train_loss=29.0921 train_acc=0.9113 | test_loss_sum=29.7044 test_loss_step=0.4411 test_acc=0.9144 | lr=0.006561
epoch 043 | train_loss=28.7803 train_acc=0.9155 | test_loss_sum=30.7234 test_loss_step=0.4283 test_acc=0.9170 | lr=0.006561
epoch 044 | train_loss=29.1707 train_acc=0.9144 | test_loss_sum=32.9651 test_loss_step=0.4610 test_acc=0.9056 | lr=0.006561
epoch 045 | train_loss=30.3553 train_acc=0.9098 | test_loss_sum=31.1158 test_loss_step=0.4816 test_acc=0.9079 | lr=0.006561
epoch 046 | train_loss=29.7291 train_acc=0.9119 | test_loss_sum=33.7441 test_loss_step=0.4553 test_acc=0.9129 | lr=0.006561
epoch 047 | train_loss=30.5994 train_acc=0.9135 | test_loss_sum=31.9972 test_loss_step=0.4700 test_acc=0.9087 | lr=0.006561
epoch 048 | train_loss=29.5308 train_acc=0.9133 | test_loss_sum=32.6512 test_loss_step=0.4514 test_acc=0.9155 | lr=0.006561
epoch 049 | train_loss=29.2049 train_acc=0.9142 | test_loss_sum=30.1736 test_loss_step=0.4573 test_acc=0.9138 | lr=0.006561
epoch 050 | train_loss=28.2406 train_acc=0.9149 | test_loss_sum=32.1529 test_loss_step=0.4398 test_acc=0.9149 | lr=0.006561
epoch 051 | train_loss=28.5507 train_acc=0.9111 | test_loss_sum=30.3145 test_loss_step=0.4522 test_acc=0.9139 | lr=0.005905
epoch 052 | train_loss=28.8752 train_acc=0.9137 | test_loss_sum=28.9490 test_loss_step=0.4586 test_acc=0.9151 | lr=0.005905
epoch 053 | train_loss=28.3667 train_acc=0.9158 | test_loss_sum=29.2482 test_loss_step=0.4601 test_acc=0.9133 | lr=0.005905
epoch 054 | train_loss=28.2521 train_acc=0.9159 | test_loss_sum=29.6144 test_loss_step=0.4431 test_acc=0.9184 | lr=0.005905
epoch 055 | train_loss=27.8241 train_acc=0.9167 | test_loss_sum=28.4194 test_loss_step=0.4522 test_acc=0.9169 | lr=0.005905
epoch 056 | train_loss=27.2148 train_acc=0.9166 | test_loss_sum=28.9073 test_loss_step=0.4599 test_acc=0.9127 | lr=0.005905
epoch 057 | train_loss=28.1992 train_acc=0.9162 | test_loss_sum=30.5266 test_loss_step=0.4413 test_acc=0.9123 | lr=0.005905
epoch 058 | train_loss=26.8474 train_acc=0.9191 | test_loss_sum=29.0014 test_loss_step=0.4386 test_acc=0.9194 | lr=0.005905
epoch 059 | train_loss=27.1929 train_acc=0.9183 | test_loss_sum=29.4303 test_loss_step=0.4308 test_acc=0.9215 | lr=0.005905
epoch 060 | train_loss=28.1774 train_acc=0.9168 | test_loss_sum=28.4478 test_loss_step=0.4492 test_acc=0.9155 | lr=0.005905
epoch 061 | train_loss=27.2520 train_acc=0.9185 | test_loss_sum=30.6899 test_loss_step=0.4397 test_acc=0.9172 | lr=0.005314
epoch 062 | train_loss=27.8046 train_acc=0.9195 | test_loss_sum=29.7043 test_loss_step=0.4375 test_acc=0.9175 | lr=0.005314
epoch 063 | train_loss=27.2985 train_acc=0.9187 | test_loss_sum=28.3603 test_loss_step=0.4178 test_acc=0.9223 | lr=0.005314
epoch 064 | train_loss=27.7546 train_acc=0.9194 | test_loss_sum=27.7194 test_loss_step=0.4451 test_acc=0.9181 | lr=0.005314
epoch 065 | train_loss=27.4906 train_acc=0.9191 | test_loss_sum=29.8827 test_loss_step=0.4472 test_acc=0.9161 | lr=0.005314
epoch 066 | train_loss=27.5736 train_acc=0.9196 | test_loss_sum=29.4410 test_loss_step=0.4288 test_acc=0.9175 | lr=0.005314
epoch 067 | train_loss=27.0756 train_acc=0.9197 | test_loss_sum=30.4813 test_loss_step=0.4318 test_acc=0.9169 | lr=0.005314
epoch 068 | train_loss=27.1570 train_acc=0.9206 | test_loss_sum=27.7219 test_loss_step=0.4268 test_acc=0.9200 | lr=0.005314
epoch 069 | train_loss=26.5455 train_acc=0.9211 | test_loss_sum=27.8300 test_loss_step=0.4338 test_acc=0.9208 | lr=0.005314
epoch 070 | train_loss=26.2822 train_acc=0.9203 | test_loss_sum=28.8078 test_loss_step=0.4587 test_acc=0.9180 | lr=0.005314
epoch 071 | train_loss=26.3997 train_acc=0.9221 | test_loss_sum=27.6693 test_loss_step=0.4254 test_acc=0.9219 | lr=0.004783
epoch 072 | train_loss=25.5468 train_acc=0.9242 | test_loss_sum=29.2990 test_loss_step=0.4242 test_acc=0.9187 | lr=0.004783
epoch 073 | train_loss=25.7564 train_acc=0.9244 | test_loss_sum=28.8950 test_loss_step=0.4189 test_acc=0.9249 | lr=0.004783
epoch 074 | train_loss=25.7127 train_acc=0.9238 | test_loss_sum=28.4132 test_loss_step=0.4288 test_acc=0.9195 | lr=0.004783
epoch 075 | train_loss=25.6318 train_acc=0.9229 | test_loss_sum=28.4835 test_loss_step=0.4256 test_acc=0.9172 | lr=0.004783
epoch 076 | train_loss=27.3780 train_acc=0.9216 | test_loss_sum=29.4075 test_loss_step=0.4494 test_acc=0.9177 | lr=0.004783
epoch 077 | train_loss=25.6598 train_acc=0.9225 | test_loss_sum=28.1311 test_loss_step=0.4458 test_acc=0.9208 | lr=0.004783
epoch 078 | train_loss=25.6093 train_acc=0.9226 | test_loss_sum=30.1963 test_loss_step=0.4284 test_acc=0.9215 | lr=0.004783
epoch 079 | train_loss=25.2355 train_acc=0.9229 | test_loss_sum=26.4038 test_loss_step=0.4312 test_acc=0.9245 | lr=0.004783
epoch 080 | train_loss=25.7131 train_acc=0.9217 | test_loss_sum=29.8068 test_loss_step=0.4680 test_acc=0.9132 | lr=0.004783
epoch 081 | train_loss=25.8898 train_acc=0.9209 | test_loss_sum=27.4581 test_loss_step=0.4303 test_acc=0.9193 | lr=0.004305
epoch 082 | train_loss=26.2876 train_acc=0.9192 | test_loss_sum=27.5703 test_loss_step=0.4389 test_acc=0.9194 | lr=0.004305
epoch 083 | train_loss=26.3675 train_acc=0.9222 | test_loss_sum=31.1082 test_loss_step=0.4362 test_acc=0.9150 | lr=0.004305
epoch 084 | train_loss=26.1437 train_acc=0.9226 | test_loss_sum=27.2594 test_loss_step=0.4364 test_acc=0.9216 | lr=0.004305
epoch 085 | train_loss=25.4524 train_acc=0.9247 | test_loss_sum=26.7447 test_loss_step=0.4203 test_acc=0.9255 | lr=0.004305
epoch 086 | train_loss=25.2671 train_acc=0.9240 | test_loss_sum=27.2717 test_loss_step=0.4248 test_acc=0.9245 | lr=0.004305
epoch 087 | train_loss=25.2259 train_acc=0.9237 | test_loss_sum=25.9298 test_loss_step=0.4322 test_acc=0.9225 | lr=0.004305
epoch 088 | train_loss=25.7086 train_acc=0.9231 | test_loss_sum=28.8573 test_loss_step=0.4349 test_acc=0.9185 | lr=0.004305
epoch 089 | train_loss=26.0953 train_acc=0.9219 | test_loss_sum=26.4796 test_loss_step=0.4252 test_acc=0.9243 | lr=0.004305

epoch 090 | train_loss=25.4233 train_acc=0.9222 | test_loss_sum=28.5468 test_loss_step=0.4282 test_acc=0.9206 | lr=0.004305
epoch 091 | train_loss=25.1319 train_acc=0.9258 | test_loss_sum=27.7257 test_loss_step=0.4315 test_acc=0.9217 | lr=0.003874
epoch 092 | train_loss=25.0724 train_acc=0.9249 | test_loss_sum=27.4060 test_loss_step=0.4206 test_acc=0.9222 | lr=0.003874
epoch 093 | train_loss=24.8496 train_acc=0.9248 | test_loss_sum=27.2191 test_loss_step=0.4199 test_acc=0.9266 | lr=0.003874
