import csv
import copy
import argparse
import itertools
from collections import Counter
from collections import deque

import cv2 as cv
import numpy as np
import mediapipe as mp

from utils import CvFpsCalc
from model import KeyPointClassifier
from model import PointHistoryClassifier
from model import DigitClassifier
import time
from mediapipe.framework.formats import landmark_pb2

import os
import psutil
import serial
class GestureSequenceDetector:
    """
    用于识别 OPEN -> FIST -> OPEN 序列
    """

    STATE_IDLE = 0
    STATE_GOT_OPEN_1 = 1
    STATE_GOT_FIST = 2

    def __init__(self,
                 open_id,
                 fist_id,
                 stable_window_size=7,
                 stable_threshold=0.7,
                 step_timeout=0.5,
                 cooldown_time=0.2):
        self.open_id = open_id
        self.fist_id = fist_id

        self.stable_window = deque(maxlen=stable_window_size)
        self.stable_threshold = stable_threshold

        self.state = self.STATE_IDLE
        self.last_state_time = 0.0

        self.cooldown_time = cooldown_time
        self.last_trigger_time = 0.0

        self.last_stable_gesture = None
        self.step_timeout = step_timeout

    def reset(self):
        """
        重置状态
        """
  
       
        self.state = self.STATE_IDLE
        self.last_state_time = time.time()

    def _get_stable_gesture(self):
        """
        对最近几帧 hand_sign_id 做投票，返回稳定手势
        """
        if len(self.stable_window) < self.stable_window.maxlen:
            return None

        counter = Counter(self.stable_window)
        gesture_id, count = counter.most_common(1)[0]
        ratio = count / len(self.stable_window)

        if ratio < self.stable_threshold:
            return None

        if gesture_id == self.open_id:
            return "OPEN"
        elif gesture_id == self.fist_id:
            return "FIST"
        else:
            return None

    def update(self, hand_sign_id):
        """
        每帧调用一次
        返回:
        - triggered: 是否成功识别序列并触发
        - stable_gesture: 当前稳定手势（OPEN/FIST/None）
        - fsm_text: 当前状态机状态文本
        """
        now = time.time()

        #冷却中：不响应
        if now - self.last_trigger_time < self.cooldown_time:
            self.stable_window.append(hand_sign_id)
            stable_gesture = self._get_stable_gesture()
            
            return False, stable_gesture, "COOLDOWN"

        self.stable_window.append(hand_sign_id)
        stable_gesture = self._get_stable_gesture()

        #没有稳定结果，不推进状态机
        if stable_gesture is None:
            #检查是否超时
            if self.state != self.STATE_IDLE:
                if now - self.last_state_time > self.step_timeout:
                    self.reset()
                   
            return False, None, self._state_name()

        #只在“稳定手势发生变化”时才作为一个新事件
        if stable_gesture == self.last_stable_gesture:
            if self.state ==self.STATE_GOT_FIST:
                if now - self.last_state_time > self.step_timeout:
                    
                    self.reset()
            
                return False, stable_gesture, self._state_name()

        self.last_stable_gesture = stable_gesture

        #状态机转移
        if self.state == self.STATE_IDLE:
            
            if stable_gesture == "OPEN":
                self.state = self.STATE_GOT_OPEN_1
              
                self.last_state_time = now

        elif self.state == self.STATE_GOT_OPEN_1:
            if now - self.last_state_time > self.step_timeout:
                self.reset()
            elif stable_gesture == "FIST":
                self.state = self.STATE_GOT_FIST
                self.last_state_time = now
            elif stable_gesture == "OPEN":
                #继续等待，不重置
                self.last_state_time = now
            else:
                #self.reset()
                pass

        elif self.state == self.STATE_GOT_FIST:
            if now - self.last_state_time > self.step_timeout:
                self.reset()
            elif stable_gesture == "OPEN":
                #识别成功，触发控制开关
                self.last_trigger_time = now
                self.reset()
                return True, stable_gesture, "TRIGGERED"
            elif stable_gesture == "FIST":
                self.last_state_time = now
            else:
                #self.reset()
                pass

        return False, stable_gesture, self._state_name()

    def _state_name(self):
        """
        返回状态文本
        """
        if self.state == self.STATE_IDLE:
            return "IDLE"
        elif self.state == self.STATE_GOT_OPEN_1:
            return "WAIT_FIST"
        elif self.state == self.STATE_GOT_FIST:
            return "WAIT_OPEN_2"
        return "UNKNOWN"
    
class Device:
    """
    通用设备类
    每个设备有：
    - 编号（1~5）
    - 名称
    - 当前状态（开/关）
    - 挡位 level（范围 0~9）
      约定：
      - 关机时 level = 0
      - 开机时默认 level = 5
    """
    def __init__(self, device_id, name, default_on_level=5, min_level=0, max_level=9):
        self.device_id = int(device_id)
        self.name = name
        self.is_on = False

        self.min_level = min_level
        self.max_level = max_level
        self.default_on_level = max(self.min_level, min(default_on_level, self.max_level))
        self.level = 0

    def toggle(self):
        self.is_on = not self.is_on
        self.level = self.default_on_level if self.is_on else 0
        state_text = "ON" if self.is_on else "OFF"
        print(f"[DEVICE] {self.name} -> {state_text}, level={self.level}")

    def set_level(self, level):
        level = max(self.min_level, min(int(level), self.max_level))
        if not self.is_on and level != 0:
            print(f"[WARN] {self.name} 当前为 OFF，只允许 level=0")
            return False

        old_level = self.level
        self.level = level

        # 只要挡位大于0，就认为设备处于开启状态
        self.is_on = self.level > 0

        if self.level != old_level:
            print(f"[DEVICE] {self.name} level -> {self.level}")
            return True
        return False

    def increase_level(self, step=1):
        if not self.is_on:
            print(f"[WARN] {self.name} 当前为 OFF，不能增加挡位")
            return False
        return self.set_level(self.level + step)

    def decrease_level(self, step=1):
        if not self.is_on:
            print(f"[WARN] {self.name} 当前为 OFF，不能降低挡位")
            return False
        changed = self.set_level(self.level - step)
        if self.level == 0:
            self.is_on = False
        return changed

    def get_state_text(self):
        return "ON" if self.is_on else "OFF"

    def get_value_text(self):
        return str(self.level)


class DeviceManager:
    """
    设备管理器
    功能：
    1. 注册多个设备
    2. 根据左手数字选择当前设备
    3. 对当前设备执行开关控制
    4. 对当前设备执行挡位控制
    5. 生成并发送 8 位控制信号：
       高 4 位 = 设备号，低 4 位 = 挡位
    """
    def __init__(self):
        self.devices = {}
        self.current_device_id = None
        self.last_selected_time = 0.0
        self.select_cooldown = 0.8

    def register_device(self, device):
        self.devices[int(device.device_id)] = device

    def normalize_device_id(self, device_id):
        try:
            device_id = int(device_id)
        except Exception:
            return None

        if device_id < 1:
            return 1
        if device_id > 5:
            return 5
        
        return device_id

    def select_device(self, device_id):
        device_id = self.normalize_device_id(device_id)
        if device_id is None:
            return False

        now = time.time()
        if now - self.last_selected_time < self.select_cooldown:
            return False

        if device_id in self.devices:
            if self.current_device_id != device_id:
                self.current_device_id = device_id
                self.last_selected_time = now
                print(f"[SELECT] 当前选中设备: {self.devices[device_id].name}")
                return True
        return False

    def get_current_device(self):
        if self.current_device_id is None:
            return None
        return self.devices.get(self.current_device_id)

    def toggle_current_device(self):
        device = self.get_current_device()
        if device is None:
            print("[WARN] 当前没有选中任何设备")
            return None
        device.toggle()
        return device

    def adjust_current_device_value(self, delta):
        device = self.get_current_device()
        if device is None:
            print("[WARN] 当前没有选中任何设备")
            return None

        if delta > 0:
            changed = device.increase_level(delta)
        elif delta < 0:
            changed = device.decrease_level(-delta)
        else:
            changed = False

        if not changed:
            print(f"[INFO] {device.name} level 未变化: {device.level}")

        return device

    def get_current_device_text(self):
        device = self.get_current_device()
        if device is None:
            return "None"
        return f"{device.name} ({device.get_state_text()}, Level={device.get_value_text()})"

    def get_device_map_text(self):
        lines = []
        for device_id, device in self.devices.items():
            lines.append(f"{device_id}:{device.name}")
        return " | ".join(lines)

    def build_current_signal(self):
        device = self.get_current_device()
        if device is None:
            return None
        signal = ((int(device.device_id)-1 & 0x0F) << 4) | (int(device.level) & 0x0F)
     
        return signal

    def send_current_signal(self, ser):
        signal = self.build_current_signal()
        device = self.get_current_device()
        if signal is None or device is None:
            return None

        ser.write(bytes([signal]))
        print(
            f"[UART] send=0x{signal:02X} "
            f"(device={device.device_id}, level={device.level}, name={device.name})"
        )
      
        return signal

def get_args():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)

    #设置窗口的宽度高度参数
    parser.add_argument("--width", help='cap width', type=int, default=960)
    parser.add_argument("--height", help='cap height', type=int, default=540)

    #不使用静态模式
    parser.add_argument('--use_static_image_mode', action='store_true')

    #检测手部的最低可信度阈值
    parser.add_argument("--min_detection_confidence",
                        help='min_detection_confidence',
                        type=float,
                        default=0.7)
    
    #手部追踪时的最低可信度阈值
    parser.add_argument("--min_tracking_confidence",
                        help='min_tracking_confidence',
                        type=int,
                        default=0.5)

    args = parser.parse_args()

    return args


def main():
    # 参数解析 ##################################################################################
    args = get_args()

    cap_device = args.device
    cap_width = args.width
    cap_height = args.height

    use_static_image_mode = args.use_static_image_mode
    min_detection_confidence = args.min_detection_confidence
    min_tracking_confidence = args.min_tracking_confidence

    use_brect = True

    # 摄像头准备 ###############################################################
    #cap = cv.VideoCapture(cap_device)
    cap = cv.VideoCapture(cap_device, cv.CAP_DSHOW)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)

    # mediapipe准备 #############################################################
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=use_static_image_mode,
        max_num_hands=2,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    # 模型加载 #############################################################
    keypoint_classifier = KeyPointClassifier()
    point_history_classifier = PointHistoryClassifier()
    digit_classifier = DigitClassifier() 

    # 设备管理器 #############################################################
    device_manager = DeviceManager()

    # 注册不同设备（左手数字 -> 对应设备）
    device_manager.register_device(Device(1, "Light"))
    device_manager.register_device(Device(2, "Fan"))
    device_manager.register_device(Device(3, "AirConditioner"))
    device_manager.register_device(Device(4, "TV"))
    device_manager.register_device(Device(5, "Curtain"))

    # with open('model/keypoint_classifier/keypoint_classifier_label.csv',
    #           encoding='utf-8-sig') as f:
    #     keypoint_classifier_labels = csv.reader(f)
    #     keypoint_classifier_labels = [
    #         row[0] for row in keypoint_classifier_labels
    #     ]
     
    
    keypoint_classifier_labels = ['Open', 'Close', 'Pointer', 'OK']         #手势分类标签
    digit_labels = ['1', '2', '3', '4', '5', '6', '7', '8', '9']            #数字分类标签

    with open(
            'model/point_history_classifier/point_history_classifier_label.csv',
            encoding='utf-8-sig') as f:
        point_history_classifier_labels = csv.reader(f)
        point_history_classifier_labels = [
            row[0] for row in point_history_classifier_labels
        ]
   


    # with open('model/digit_classifier/number.csv', encoding='utf-8-sig') as f:
    #     digit_labels = [row[0] for row in csv.reader(f)]

    #手势序列检测器
    gesture_sequence_detector = GestureSequenceDetector(
        open_id=0,
        fist_id=1,
        stable_window_size=7,   #最近7帧投票
        stable_threshold=0.7,   #至少70%一致才算稳定
        step_timeout=1.2,       #每一步最多间隔1.2秒
        cooldown_time=0.5       #触发后冷却时间
    )
    #FPS计算器
    cvFpsCalc = CvFpsCalc(buffer_len=10)

    #？？？
    history_length = 16
    point_history = deque(maxlen=history_length)

    #？？？
    finger_gesture_history = deque(maxlen=history_length)
    # 动态手势控制挡位：冷却与去重
    dynamic_adjust_cooldown = 0.35   # 两次调节最小间隔（秒）
    last_dynamic_adjust_time = 0.0
    last_dynamic_gesture_id = 0
    mode = 0

    #记录时间
    process = psutil.Process(os.getpid())
    last_perf_log_time = time.time()

    #记录cpu资源占用
    process.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    ser = serial.Serial(
    port='COM8',       # 改成你自己的串口号
    baudrate=115200,   # 要和STM32一致
    bytesize=8,
    parity='N',
    stopbits=1,
    timeout=1
    )
    while True:

        frame_start_time = time.time()

        fps = cvFpsCalc.get()
        stable_gesture_text = ""            #稳定的手势文本
        fsm_state_text = ""                 #状态机状态文本

        #模式切换
        key = cv.waitKey(10)
       
        if key == 27:  
            break
        number, mode = select_mode(key, mode)
        
        #摄像头读取
        ret, image = cap.read()
        if not ret:
            break
        image = cv.flip(image, 1)           #左右翻转
        debug_image = image.copy()          #复制图像

       
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)            #图像格式转换

        image.flags.writeable = False
        results = hands.process(image)          #检测手部
        image.flags.writeable = True
        hand_count = 0
        #如果检测到手部
        if results.multi_hand_landmarks is not None:

            hand_count = len(results.multi_hand_landmarks)
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                """
                hand_landmarks:手部关键点
                handedness:手部方向(左右)
                """
                
                hand_label = handedness.classification[0].label     #左手或右手

                
                brect = calc_bounding_rect(debug_image, hand_landmarks)     #计算手部边界框
               
                landmark_list = calc_landmark_list(debug_image, hand_landmarks) #提取手部关键点
        
                #预处理手部关键点列表
                pre_processed_landmark_list = pre_process_landmark( 
                    landmark_list)
               
               #预处理？？？
                pre_processed_point_history_list = pre_process_point_history(
                    debug_image, point_history)
                
                # Write to the dataset file
                # logging_csv(number, mode, pre_processed_landmark_list,
                #             pre_processed_point_history_list)

                #手势分类
                if hand_label == "Right":
                    hand_sign_id = keypoint_classifier(pre_processed_landmark_list)     #手势分类推理

                    """
                    triggered:是否触发
                    stable_gesture:手势
                    fsm_text:状态机状态文本
                    """
                    triggered, stable_gesture, fsm_text = gesture_sequence_detector.update(hand_sign_id)
                    stable_gesture_text = stable_gesture if stable_gesture is not None else ""
                    fsm_state_text = fsm_text
                    if triggered:
                        controlled_device = device_manager.toggle_current_device()
                        if controlled_device is not None:
                            print(f"[ACTION] 已控制设备: {controlled_device.name}")
                            
                            device_manager.send_current_signal(ser)

                    if hand_sign_id == 2:  # Point gesture
                        point_history.append(landmark_list[8])
                    else:
                        point_history.append([0, 0])
                        # stable_gesture_text = ""
                        # fsm_state_text = "NO_HAND"

                    #？？？
                    finger_gesture_id = 0
                    point_history_len = len(pre_processed_point_history_list)
                    if point_history_len == (history_length * 2):
                        finger_gesture_id = point_history_classifier(
                            pre_processed_point_history_list)

                    #？？？
                    finger_gesture_history.append(finger_gesture_id)
                    most_common_fg_id = Counter(
                        finger_gesture_history).most_common()
                    
                    if len(most_common_fg_id) > 0:
                        dynamic_gesture_id = most_common_fg_id[0][0]
                        if 0 <= dynamic_gesture_id < len(point_history_classifier_labels):
                            dynamic_gesture_label = point_history_classifier_labels[dynamic_gesture_id]

                    # -------------------------------------------------
                    # 右手动态轨迹控制当前设备挡位
                    # 约定：
                    # id == 1 -> 顺时针 -> 挡位 +1
                    # id == 2 -> 逆时针 -> 挡位 -1
                    # -------------------------------------------------
                    now_time = time.time()

                    # 只有在右手做 Point 手势时，才允许动态轨迹控制
                    if hand_sign_id == 2 and dynamic_gesture_id in [1, 2]:
                        # 去重 + 冷却：避免同一个动态手势连续多帧疯狂触发
                        if (
                                now_time - last_dynamic_adjust_time > dynamic_adjust_cooldown):

                            if dynamic_gesture_id == 1:
                                controlled_device = device_manager.adjust_current_device_value(+1)
                                if controlled_device is not None:
                                    print(f"[ACTION] {controlled_device.name} 挡位增加到 {controlled_device.level}")
                                    device_manager.send_current_signal(ser)

                            elif dynamic_gesture_id == 2:
                                controlled_device = device_manager.adjust_current_device_value(-1)
                                if controlled_device is not None:
                                    print(f"[ACTION] {controlled_device.name} 挡位减小到 {controlled_device.level}")
                                    device_manager.send_current_signal(ser)

                            last_dynamic_adjust_time = now_time
                            last_dynamic_gesture_id = dynamic_gesture_id

                            # 关键：触发后清空历史，等待重新积累一段新轨迹
                            point_history.clear()
                            finger_gesture_history.clear()
                            last_dynamic_gesture_id = 0
                    else:
                        # 不处于有效动态控制状态时，允许下一次重新触发
                        last_dynamic_gesture_id = 0

                    debug_image = draw_info_text(
                        debug_image,
                        brect,
                        handedness,
                        keypoint_classifier_labels[hand_sign_id],
                        point_history_classifier_labels[most_common_fg_id[0][0]],
                    )
                    #print(point_history_classifier_labels[most_common_fg_id[0][0]], most_common_fg_id)
                elif hand_label == "Left":
                    # 左手：数字手势选择设备，限定 1~5，超过 5 按 5 处理
                    digit_id = digit_classifier(pre_processed_landmark_list)
                   
                    digit_text = digit_labels[digit_id]
                    selected_device_id = min(max(int(digit_text), 1), 5)
                 
                    changed = device_manager.select_device(selected_device_id)
                    if changed and hand_count >=2:
                        device_manager.send_current_signal(ser)

                    # 在界面上显示识别到的数字和映射后的设备号
                    cv.putText(
                        debug_image,
                        f"Left Hand Digit: {digit_text} -> Device {selected_device_id}",
                        (10, 200),
                        cv.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2
                    )

                    cv.putText(
                        debug_image,
                        f"Selected Device: {device_manager.get_current_device_text()}",
                        (10, 230),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )
                debug_image = draw_bounding_rect(use_brect, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                
        else:
            point_history.append([0, 0])

        debug_image = draw_point_history(debug_image, point_history)
        debug_image = draw_info(debug_image, fps, mode, number,
                                stable_gesture_text, fsm_state_text)

        cv.putText(
            debug_image,
            "Device Map: " + device_manager.get_device_map_text(),
            (10, 260),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv.putText(
            debug_image,
            "Current Device: " + device_manager.get_current_device_text(),
            (10, 290),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        current_signal = device_manager.build_current_signal()
        if current_signal is not None:
            cv.putText(
                debug_image,
                f"UART: 0x{current_signal:02X} (High=device, Low=level)",
                (10, 320),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 200, 0),
                2
            )

        frame_total_time = (time.time() - frame_start_time) * 1000 
        now = time.time()
        if now - last_perf_log_time >= 1.0:
            cpu_percent_process = process.cpu_percent(interval=None)
            memory_mb = process.memory_info().rss / 1024 / 1024
            cpu_percent_system = psutil.cpu_percent(interval=None)

            # print(
            #     f"[PERF] FPS={fps}, "
            #     f"FrameTime={frame_total_time:.2f} ms, "
            #     f"ProcessCPU={cpu_percent_process:.1f}%, "
            #     f"SystemCPU={cpu_percent_system:.1f}%, "
            #     f"Memory={memory_mb:.1f} MB"
            # )

            last_perf_log_time = now

        #屏幕显示
        cv.imshow('Hand Gesture Recognition', debug_image)

 


    cap.release()
    cv.destroyAllWindows()


def select_mode(key, mode):
    number = -1
    if 48 <= key <= 57:  # 0 ~ 9
        number = key - 48
    if key == 110:  # n
        mode = 0
    if key == 107:  # k
        mode = 1
    if key == 104:  # h
        mode = 2
    return number, mode


def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_array = np.empty((0, 2), int)

    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point = [np.array((landmark_x, landmark_y))]

        landmark_array = np.append(landmark_array, landmark_point, axis=0)

    x, y, w, h = cv.boundingRect(landmark_array)

    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    # Keypoint
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        # landmark_z = landmark.z

        landmark_point.append([landmark_x, landmark_y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]

        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

    # Convert to a one-dimensional list
    temp_landmark_list = list(
        itertools.chain.from_iterable(temp_landmark_list))

    # Normalization
    max_value = max(list(map(abs, temp_landmark_list)))

    def normalize_(n):
        return n / max_value

    temp_landmark_list = list(map(normalize_, temp_landmark_list))

    return temp_landmark_list


def pre_process_point_history(image, point_history):
    image_width, image_height = image.shape[1], image.shape[0]

    temp_point_history = copy.deepcopy(point_history)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, point in enumerate(temp_point_history):
        if index == 0:
            base_x, base_y = point[0], point[1]

        temp_point_history[index][0] = (temp_point_history[index][0] -
                                        base_x) / image_width
        temp_point_history[index][1] = (temp_point_history[index][1] -
                                        base_y) / image_height

    # Convert to a one-dimensional list
    temp_point_history = list(
        itertools.chain.from_iterable(temp_point_history))

    return temp_point_history


def logging_csv(number, mode, landmark_list, point_history_list):
    if mode == 0:
        pass
    if mode == 1 and (0 <= number <= 9):
        csv_path = 'model/keypoint_classifier/keypoint.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *landmark_list])
    if mode == 2 and (0 <= number <= 9):
        csv_path = 'model/point_history_classifier/point_history.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *point_history_list])
    return


def draw_landmarks(image, landmark_point):
    if len(landmark_point) > 0:
        # Thumb
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (255, 255, 255), 2)

        # Index finger
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (255, 255, 255), 2)

        # Middle finger
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (255, 255, 255), 2)

        # Ring finger
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (255, 255, 255), 2)

        # Little finger
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (255, 255, 255), 2)

        # Palm
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (255, 255, 255), 2)

    # Key Points
    for index, landmark in enumerate(landmark_point):
        if index == 0:  # 手首1
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 1:  # 手首2
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 2:  # 親指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 3:  # 親指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 4:  # 親指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 5:  # 人差指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 6:  # 人差指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 7:  # 人差指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 8:  # 人差指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 9:  # 中指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 10:  # 中指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 11:  # 中指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 12:  # 中指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 13:  # 薬指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 14:  # 薬指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 15:  # 薬指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 16:  # 薬指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 17:  # 小指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 18:  # 小指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 19:  # 小指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 20:  # 小指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)

    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        # Outer rectangle
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]),
                     (0, 0, 0), 1)

    return image


def draw_info_text(image, brect, handedness, hand_sign_text,
                   finger_gesture_text):
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22),
                 (0, 0, 0), -1)

    info_text = handedness.classification[0].label[0:]
    if hand_sign_text != "":
        info_text = info_text + ':' + hand_sign_text
    cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

    if finger_gesture_text != "": #  如果有手指手势文本，则在图像上绘制该信息
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                   cv.LINE_AA)

    return image

# def draw_number_text(image,)


def draw_point_history(image, point_history):
    for index, point in enumerate(point_history):
        if point[0] != 0 and point[1] != 0:
            cv.circle(image, (point[0], point[1]), 1 + int(index / 2),
                      (152, 251, 152), 2)

    return image


def draw_info(image, fps, mode, number, stable_gesture_text="", fsm_text=""):
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (255, 255, 255), 2, cv.LINE_AA)

    mode_string = ['Logging Key Point', 'Logging Point History']
    if 1 <= mode <= 2:
        cv.putText(image, "MODE:" + mode_string[mode - 1], (10, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                   cv.LINE_AA)
        if 0 <= number <= 9:
            cv.putText(image, "NUM:" + str(number), (10, 110),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                       cv.LINE_AA)
    if stable_gesture_text != "":
        cv.putText(image, "Stable Gesture:" + stable_gesture_text, (10, 140),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "Stable Gesture:" + stable_gesture_text, (10, 140),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA)

    if fsm_text != "":
        cv.putText(image, "Sequence State:" + fsm_text, (10, 170),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "Sequence State:" + fsm_text, (10, 170),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA)
        

    return image



if __name__ == '__main__':
    main()
