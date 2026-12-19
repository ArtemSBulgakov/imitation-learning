# Imitation Learning: Quadrotor Target Following

Vision-based imitation learning (BC, DART, DAgger) для квадрокоптера Skydio X2, который следует за наземной машиной по данным бортовой камеры. Симуляция — MuJoCo.

[Презентация](./presentation.pdf)

## Демонстрация

Сравнение четырёх контроллеров на одном сценарии (сверху вниз, слева направо: эксперт, BC, DART, DAgger):

<video src="demo.mp4" controls muted loop autoplay width="100%"></video>

## Установка и запуск

```bash
uv sync
uv run mjpython -m imitation_learning.scripts.live_demo
```

Интерактивная демонстрация в окне MuJoCo (на Linux вместо `mjpython` можно `python`).

Клавиши в окне:

| Клавиша | Действие |
|---|---|
| `1`–`4` | expert / BC / DART / DAgger |
| `N` | следующий контроллер |
| `R` | перезапуск сценария |
| `F` | следующий тип траектории цели |

Дополнительные аргументы: `--family`, `--seed`, `--duration`, `--speed` — см. `uv run mjpython -m imitation_learning.scripts.live_demo --help`.
