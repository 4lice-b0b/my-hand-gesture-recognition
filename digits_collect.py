import os
import cv2 as cv
import mediapipe as mp
import csv
import copy
import itertools

# --- 配置区域 ---
# 你的图片数据集根目录，结构建议为：dataset/0/, dataset/1/ ...
DATASET_PATH = 'resources/Main' 
# 输出的 CSV 文件路径
OUTPUT_CSV = 'model/digit_classifier/number.csv'

def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    # 1. 转换为相对坐标（以手腕点为原点）
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

    # 2. 转换为一维列表
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))

    # 3. 归一化（除以最大绝对值）
    max_value = max(list(map(abs, temp_landmark_list)))
    def normalize_(n):
        return n / max_value if max_value != 0 else 0
    temp_landmark_list = list(map(normalize_, temp_landmark_list))

    return temp_landmark_list

def main():
    # 初始化 MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,  # 静态图片模式识别更准
        max_num_hands=1,         # 每次只处理一只手
        min_detection_confidence=0.5
    )

    # 准备写入 CSV
    if not os.path.exists(os.path.dirname(OUTPUT_CSV)):
        os.makedirs(os.path.dirname(OUTPUT_CSV))

    f = open(OUTPUT_CSV, 'w', newline="")
    writer = csv.writer(f)

    # 遍历文件夹
    # 假设文件夹名字就是标签（0-9）
    sub_dirs = sorted(os.listdir(DATASET_PATH))
    
    total_count = 0
    success_count = 0

    for label_dir in sub_dirs:
        dir_path = os.path.join(DATASET_PATH, label_dir)
        if not os.path.isdir(dir_path):
            continue
        
        # 将文件夹名转为整数标签
        try:
            label = int(label_dir)
        except ValueError:
            print(f"跳过非数字目录: {label_dir}")
            continue

        print(f"正在处理标签 {label} 的图片...")

        for img_name in os.listdir(dir_path):
            img_path = os.path.join(dir_path, img_name)
            image = cv.imread(img_path)
            if image is None:
                continue

            total_count += 1
            # 转换颜色空间
            image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            results = hands.process(image_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    # 关键点：只提取左手（或者你可以强制提取所有手，取决于你数据集是否纯净）
                    # 注意：MediaPipe 在 static_image_mode 下对左右手判断有时会受镜像影响
                    # 如果你确定数据集全是左手，可以去掉 label 判断
                    
                    image_width, image_height = image.shape[1], image.shape[0]
                    landmark_list = []
                    for landmark in hand_landmarks.landmark:
                        lx = min(int(landmark.x * image_width), image_width - 1)
                        ly = min(int(landmark.y * image_height), image_height - 1)
                        landmark_list.append([lx, ly])

                    # 预处理
                    processed_list = pre_process_landmark(landmark_list)
                    
                    # 写入 CSV (格式: label, x1, y1, x2, y2...)
                    writer.writerow([label, *processed_list])
                    success_count += 1
            else:
                print(f"无法识别手部: {img_path}")

    f.close()
    hands.close()
    print(f"处理完成！成功提取 {success_count}/{total_count} 张图片的数据。")
    print(f"数据已保存至: {OUTPUT_CSV}")

if __name__ == '__main__':
    main()