import numpy as np


def activation_function(x, T):
    return np.piecewise(x,
                        [x <= 0, (x > 0) & (x <= T), x > T],
                        [0, lambda x: x, T])


E1 = np.array([
    1, -1, -1, 1,
    1, -1, -1, 1,
    1, 1, 1, 1,
    1, -1, -1, 1
])

E2 = np.array([
    -1, 1, 1, -1,
    1, -1, 1, 1,
    1, 1, -1, 1,
    -1, 1, 1, -1
])

print("Еталон 1:")
for row in np.where(E1 > 0, '■ ', '◻ ').reshape(4, 4):
    print("".join(row))

print("\nЕталон 2:")
for row in np.where(E2 > 0, '■ ', '◻ ').reshape(4, 4):
    print("".join(row))

E = np.column_stack((E1, E2))
N = E.shape[0]
M_classes = E.shape[1]

W = E / 2.0
T = N / 2.0

epsilon = 1.0 / N
E_max = 0.001

print(f"\nМатриця еталонних векторів \n{E.T} \nМатриця ваг \n{W.T} \nN={N} \nM={M_classes} \nT={T} \nepsilon={epsilon} \nE_max={E_max}")

x_input = (
#     np.array([
#     1, -1, 1, -1,
#     1, -1, 1, 1,
#     1, 1, -1, 1,
#     -1, 1, 1, -1
# ]))

np.array([
    -1, 1, 1, -1,
    -1, -1, 1, 1,
    -1, 1, -1, 1,
    -1, 1, 1, -1
])) if 2 == 1 else (
np.array([
    1, -1, -1, 1,
    1,  1, -1, 1,
    1,  1, -1, 1,
    1, -1, -1, 1
]))

print("\nЗашумлений образ:")
for row in np.where(x_input > 0, '■ ', '◻ ').reshape(4, 4):
    print("".join(row))
print("-" * 30)

u1 = np.dot(x_input, W) + T
y1 = activation_function(u1, T)

print(f"Оцінки схожості після 1-го шару: {y1}")

y2_current = y1.copy()
iteration = 0

while True:
    iteration += 1
    y2_new = np.zeros(M_classes)

    for j in range(M_classes):
        sum_others = np.sum(y2_current) - y2_current[j]
        y2_new[j] = activation_function(y2_current[j] - epsilon * sum_others, T)

    print(f"Ітерація {iteration}: {y2_new}")

    if np.linalg.norm(y2_new - y2_current) <= E_max:
        break

    y2_current = y2_new.copy()

winner_index = np.argmax(y2_new)
print("-" * 30)
print(f"Мережа стабілізувалася.")
print(f"Переміг еталон №{winner_index + 1}")