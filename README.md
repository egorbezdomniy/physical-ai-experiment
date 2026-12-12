# Самостоятельный эксперимент PandaPickCube PPO

Изменён один параметр, env_cfg.reward_config.scales.box_target: 8.0 → 4.0.
До запуска ожидалось снижение финальной награды и SR минимум на 2 эпизода из 10: целевое положение куба меньше влияет на награду.
В обоих запусках 512 сред, 1001 итерация, seed обучения 1. Оценка на 10 одинаковых seed 42–51, успех при расстоянии до цели < 0.05 м.

| Запуск | Вес box_target | Изменение в коде | Команда запуска | mean_reward | SR | Время, с | Захваты | Средняя финальная ошибка, м |
|---|---:|---|---|---:|---:|---:|---:|---:|
| baseline | 8 | — | python train.py --exp_name baseline --num_envs 512 --max_iters 1001 --seed 1 | 699.515 | 0/10 | 1135 | 0/10 | 0.368 |
| box_target_4 | 4 | env_cfg.reward_config.scales.box_target = 4.0 | EXPERIMENT_BOX_TARGET=4 python train.py --exp_name box_target_4 --num_envs 512 --max_iters 1001 --seed 1 | 647.829 | 0/10 | 1122 | 0/10 | 0.368 |

Изменение mean_reward: -51.686. Гипотеза по награде подтвердилась.
Изменение SR: +0 эпизодов из 10. Гипотеза по SR не подтвердилась.
Награда снизилась на 7,4%, а доля успехов осталась нулевой. Ни одна политика не захватила куб, а средняя ошибка осталась 36,8 см при пороге 5 см. При нулевом SR baseline предсказанное падение на два успеха невозможно. Расхождение метрик связано с изменением веса компоненты награды, как в опытах курса. Изменение веса напрямую меняет шкалу награды, поэтому качество доставки оценивается по SR и финальному расстоянию. Один seed обучения и 10 эпизодов ограничивают обобщаемость.

## Воспроизведение

Код основан на [Практике 1, коммит 70ea0fe](https://github.com/novikov-denis/ap-physicalai-1/tree/70ea0fe). Оба обучения прошли на NVIDIA T4 с 512 средами. Исходные [лог baseline](baseline/training.log) и [лог изменённого запуска](box_target_4/training.log) фиксируют вес, количество сред и итераций. Финальная `Train/mean_reward` взята из TensorBoard на шаге 1000.

В Linux или Colab с установленным PyTorch и CUDA выполните из корня распакованного архива:

```bash
python -m pip install "playground[learning]==0.1.0" "mujoco==3.5.0" "mujoco-mjx==3.5.0" "rsl-rl-lib==5.5.2" "tensordict==0.15.6" "tensorboard==2.21.0"
python -m pip uninstall -y jax-cuda13-plugin jax-cuda13-pjrt
python -m pip install "jax[cuda12]==0.6.2"
cd source
env -u EXPERIMENT_BOX_TARGET python train.py --exp_name baseline --num_envs 512 --max_iters 1001 --seed 1
EXPERIMENT_BOX_TARGET=4 python train.py --exp_name box_target_4 --num_envs 512 --max_iters 1001 --seed 1
```

Для проверки приложенных моделей обучение можно пропустить. Первый запуск среды загружает модели робота из MuJoCo Menagerie. Выполните из папки `source`:

```bash
python evaluate_headless.py --checkpoint ../baseline/model_1000.pt --episodes 10 --seed 42
python evaluate_headless.py --checkpoint ../box_target_4/model_1000.pt --episodes 10 --seed 42
```

Обе оценки используют штатный вес 8.0. В [metrics.json](metrics.json) для каждого эпизода по порядку записаны суммарная награда, флаг захвата, флаг успеха и конечное расстояние в метрах. Строки идут в порядке seed 42–51. На CPU для оценки используйте обычный `jax==0.6.2`, без дополнения CUDA, и добавьте аргумент `--device cpu`. Небольшие различия физических траекторий между CPU и GPU возможны.

Версии пакетов исходного прогона на T4:

- jax==0.6.2
- jaxlib==0.6.2
- jax-cuda12-plugin==0.6.2
- jax-cuda12-pjrt==0.6.2
- torch==2.14.1+cu130
- mujoco==3.5.0
- mujoco-mjx==3.5.0
- rsl-rl-lib==5.5.2
- tensordict==0.15.6
- tensorboard==2.21.0
