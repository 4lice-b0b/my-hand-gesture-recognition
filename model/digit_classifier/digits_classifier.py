#!/usr/bin/env python
# -*- coding: utf-8 -*-
import numpy as np
import tensorflow as tf

class DigitClassifier(object):
    def __init__(
        self,
        # 默认指向你训练后生成的左手数字模型路径
        model_path='model/digit_classifier/digits_classifier.tflite',
        num_threads=1,
    ):
        # 初始化 TFLite 解释器
        self.interpreter = tf.lite.Interpreter(model_path=model_path,
                                               num_threads=num_threads)

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def __call__(
        self,
        landmark_list,
    ):
        """
        输入: 归一化后的关键点列表 (21个点, 42个坐标值)
        输出: 识别到的数字索引 (0-9)
        """
        input_details_tensor_index = self.input_details[0]['index']
        
        # 将输入列表转为 float32 类型的 numpy 数组并送入模型
        self.interpreter.set_tensor(
            input_details_tensor_index,
            np.array([landmark_list], dtype=np.float32))
        
        # 执行推理
        self.interpreter.invoke()

        output_details_tensor_index = self.output_details[0]['index']

        # 获取模型输出结果（通常是 Softmax 后的概率分布）
        result = self.interpreter.get_tensor(output_details_tensor_index)

        # 取概率最大的索引作为预测数字
        result_index = np.argmax(np.squeeze(result))

        return result_index