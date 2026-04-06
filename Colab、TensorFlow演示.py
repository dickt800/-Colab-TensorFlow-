# ============================================
# 导入库
# ============================================

import numpy as np                    # 数值计算
import matplotlib.pyplot as plt       # 画图（可视化）
import tensorflow as tf               # 神经网络框架
import time                           # 计时用


# ============================================
# 1️⃣ 生成数据（真实函数 sin(x)）
# ============================================

# 在 [-2π, 2π] 之间生成200个等间距点
x_values = np.linspace(-2 * np.pi, 2 * np.pi, 200).reshape(-1, 1) # 修正：重塑为 (样本数, 1)

# 计算真实函数值（标签）
y_true = np.sin(x_values)


# ============================================
# 2️⃣ 构建神经网络模型
# ============================================

# Sequential = 按顺序堆叠网络层
model = tf.keras.Sequential([
    # 第一层：16个神经元 + ReLU激活函数
    tf.keras.layers.Dense(16, activation='relu'),

    # 第二层：同样16个神经元
    tf.keras.layers.Dense(16, activation='relu'),

    # 输出层：1个值（预测结果）
    tf.keras.layers.Dense(1)
])

# 配置模型
model.compile(
    optimizer='adam',   # 优化器：自动调整参数
    loss='mse'          # 损失函数：均方误差（预测误差）
)


# ============================================
# 3️⃣ 自定义“回调函数”——记录每一轮训练时间
# ============================================

# Callback = 在训练过程中“插入监控”
class TimeHistory(tf.keras.callbacks.Callback):

    # 训练开始时执行
    def on_train_begin(self, logs=None):
        self.epoch_times = []  # 用来存储每一轮耗时

    # 每一轮开始时执行
    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.time()  # 记录开始时间

    # 每一轮结束时执行
    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.time() - self.start_time  # 计算耗时
        self.epoch_times.append(elapsed)         # 保存下来


# 创建回调对象
time_callback = TimeHistory()


# ============================================
# 4️⃣ 训练模型（记录总时间 + 每轮时间）
# ============================================

start_time = time.time()  # 记录训练开始时间

# 开始训练
history = model.fit(
    x_values,      # 输入数据
    y_true,        # 标签
    epochs=100,    # 训练100轮
    verbose=0,     # 不打印过程（适合演示）
    callbacks=[time_callback]  # 加入时间监控
)

total_time = time.time() - start_time  # 总耗时


# ============================================
# 5️⃣ 用模型进行预测
# ============================================

# 预测模型输出（学到的函数）
y_pred = model.predict(x_values)


# ============================================
# 6️⃣ 可视化：函数拟合效果
# ============================================

plt.figure()

# 真实函数（蓝线）
plt.plot(x_values, y_true, label="True sin(x)")

# 模型预测（橙线）
plt.plot(x_values, y_pred, label="Model prediction")

plt.legend()

# 在标题中显示训练时间（非常适合讲座）
plt.title(f"Fitting Result | Time: {total_time:.2f}s")

plt.show()


# ============================================
# 7️⃣ 可视化：Loss曲线（模型学习过程）
# ============================================

plt.figure()

# history.history['loss'] = 每一轮训练的误差
plt.plot(history.history['loss'])

plt.title("Training Loss Curve")
plt.xlabel("Epoch（训练轮数）")
plt.ylabel("Loss（误差）")

plt.show()


# ============================================
# 8️⃣ 可视化：每一轮耗时
# ============================================

plt.figure()

plt.plot(time_callback.epoch_times)

plt.title("Time per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Seconds")

plt.show()


# ============================================
# 9️⃣ 控制台输出
# ============================================

print(f"Total training time: {total_time:.4f} seconds")
print(f"Average epoch time: {np.mean(time_callback.epoch_times):.4f} seconds")