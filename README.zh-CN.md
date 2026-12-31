# lerobot_robot_openarm_wheeltec

[English](README.md)

面向 LeRobot 0.7 的双臂 OpenArm（`can0` 左臂、`can1` 右臂，Classic CAN 1 Mbps）与轮趣科技 WHEELTEC C50C 三轮全向轮底盘（串口 3，115200 8N1）组合机器人插件。

## 核心特性

- **LeRobot 0.7 自动发现**：包名 `lerobot_robot_openarm_wheeltec`，注册类型 `openarm_wheeltec`（支持 `--robot.type=openarm_wheeltec`）。
- **离线优先、导入无硬件副作用**：`protocol`、`simulator`、`base`、`arms` 均可在无 `pyserial` / `python-can` / 真机的环境下导入与测试。
- **底盘观测默认极简、按需开启详细观测**：默认仅输出实测本体速度 `x.vel`、`y.vel`、`theta.vel`（`m/s`、`m/s`、`rad/s`，ROS 右手系）；通过 `base_config` 的 `include_imu`、`include_status`、`include_odom` 或 `include_detailed_obs` 按需开启 IMU、电压/使能状态和上位机里程计积分。
- **上位机本地看门狗与停稳确认**：WHEELTEC C50C 原厂固件默认 `SecurityLevel = 1`（关闭通信丢失自动停车）。`WheeltecOmniBase` 内置 250 ms 看门狗，在超时、上行陈旧、`hold()` 或 `disconnect()` 时主动发送零速，并基于 20 Hz 上行反馈确认停稳。
- **对称的 `invert_left_gripper` 选项**：适配本机 OpenArm 2.0 左夹爪正角张开（`0° -> +46°`）、右夹爪负角张开（`0° -> -46°`）的硬件差异，开启后同步反转观测、下发指令与底层左夹爪软限位。

## 真机安全注意事项（上真机前必读）

1. 务必接入 C50C 主控板的 **串口 3（USART3）**，不要接串口 1（烧录口，重启收帧会卡死）。
2. 上电前保持**急停按下或使能开关关闭**，以跳过出厂固件开机 10–12 秒的 `0.2 m/s` 自动前进自检。
3. 落地移动前强烈建议将底盘固件 `SecurityLevel` 改为 `0` 并重烧，作为上位机异常断电时的下位机硬件兜底。

## 键盘遥控（包外测试脚本）

交互式键盘测试脚本放在包外 `scripts/keyboard_teleop.py`，保持 `src/lerobot_robot_openarm_wheeltec/` 为纯粹的 LeRobot 插件库，并**强制要求通过 `--config <工位配置.yaml>` 指定硬件参数**（端口、限速、增益、左夹爪反向等统一从配置读取，未知键或越界直接 fail-closed 报错）：

```bash
# 1. 离线仿真试跑（不连接真机，使用同一份工位配置）
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --simulate

# 2. 真机底盘急停只读检查（0 字节下发）
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --base-only --read-only --detailed-obs

# 3. 架空低速纯底盘遥控（先架空三轮，开机 13 秒后再松开急停）
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --base-only

# 4. 仅双臂键盘测试（启动时先同步当前关节角防跳变）
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --arms-only

# 5. 底盘 + 双臂联合键盘测试
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml
```

## 离线测试

```bash
pip install -e '.[dev]'
pytest
```
