"""
МОДЕЛЬ ЧЕРЕПАХИ
Эта модель симулирует "позвоночное" существо, представленное как цепочка взаимосвязанных узлов
SDF-Визуализация: Черепаха отображается с помощью шейдера
Иерархическая Структура: Черепаха состоит из нескольких отдельных частей:
Тело/Панцирь: Основная составляющая, формирующая объем
Голова: Отдельный элемент, прикрепленный к позвоночнику
Конечности (Лапки): Присоединены к определенным узлам позвоночника и имеют собственную кинематику
Глаза: Небольшие элементы, расположенные на голове
Динамическое Поведение: Черепаха способна перемещаться и реагировать на ввод пользователя

Выполненные Модификации:
Следование за курсором с задержкой (1б): Черепаха движется за курсором с небольшим запаздыванием
Подвижность Конечностей (4а): Конечности демонстрируют колебательные движения с затуханием
Послойное Цветовое Отображение (5): Существо отображается с использованием послойного смешивания цветов:
Каждый ключевой элемент (голова, панцирь, лапки, глаза) представлен как отдельный слой со своим цветом (например, зеленый панцирь, белые глаза, черные голова и лапки)
Лапки направлены в стороны: Передние лапки черепахи специально ориентированы наружу от тела
"""

from typing import Tuple, Type, Optional
import taichi as ti
import taichi.math as tm
import time
import numpy as np

LARGE_DIST = 1000.0
black = tm.vec3(0.0)
white = tm.vec3(1.0)
gray = tm.vec3(0.5)
green = tm.vec3(0.1, 0.6, 0.2) # Зеленый
orange = tm.vec3(1.0, 0.5, 0.0) #  оранжевый

@ti.func
def sd_segment(p, a, b):
    """
    Кратчайшее расстояние от точки до отрезка
        Аргументы:
        p : Рассматриваемая точка
        a : Начальная точка
        b : Конечная точка
    Возвращает:
        float: расстояние
    """
    pa = p - a
    ba = b - a
    h = tm.clamp((pa @ ba) / (ba @ ba), 0.0, 1.0)
    return (pa - ba * h).norm()

@ti.func
def sd_circle(p, r):
    """
     Расстояние от заданной точки до окружности
    Аргументы:
        p : координаты точки
        r : Радиус окружности
    Возвращает:
        float: Расстояние от точки до края окружности
    """
    return p.norm() - r

@ti.func
def sd_circle(p, r):
    """
     Знаковое расстояние от точки до окружности
    Аргументы:
        p (tm.vec2): Координаты точки
        r (float): Радиус окружности
    Возвращает:
        float:  знаковое расстояние
    """
    return p.norm() - r

@ti.func
def smoothmin(a, b, k):
    """
     Смешивает два значения расстояний
    Аргументы:
        a : Первое значение расстояния
        b : Второе значение расстояния
        k : Коэффициент сглаживания

    Возвращает:
        float:  минимальное расстояние
    """
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * (1.0 / 4.0)


@ti.func
def rot(a):
    """
  2D матрица поворота
    Аргументы:
        a : Угол поворота
    Возвращает:  Матрица поворота
    """
    c = ti.cos(a)
    s = ti.sin(a)
    return tm.mat2([c, -s], [s, c])


def to_field(
        data: np.ndarray, nptype: Type = np.float32, titype: Type = ti.f32
) -> ti.ScalarField:
    """
    Конвертирует массив NumPy в поле Taichi
    Аргументы:
        data (np.ndarray): Входной массив
        nptype (Type): Тип данных NumPy для преобразования
        titype (Type): Тип данных Taichi для поля
    Возвращает:
        ti.ScalarField: Результирующее скалярное поле Taichi
    """
    arr = np.array(data, dtype=nptype)
    field = ti.field(titype, shape=arr.size)
    field.from_numpy(arr)
    return field


@ti.data_oriented
class BaseShader:
    """
    Базовый класс для создания шейдеров на основе Taichi
    Аргументы:
        title (str): Заголовок окна для отображения шейдера
        res (Optional[Tuple[int, int]]): Разрешение (ширина, высота) окна отображения
        gamma (float): Значение гамма-коррекции для вывода цвет
    """
    def __init__(self,
                 title: str,
                 res: Optional[Tuple[int, int]] = None,
                 gamma: float = 2.2
                 ):
        self.visible = True
        self.title = title
        self.res = res if res is not None else (1000, 1000)
        self.resf = tm.vec2(*self.res)
        self.pixels = ti.Vector.field(3, dtype=ti.f32, shape=self.res)
        self.gamma = gamma

    @ti.kernel
    def init(self):
        """
        Метод инициализации, предназначенный для переопределения в производных классах
        """
        pass

    @ti.kernel
    def calculate(self, t: ti.f32, cursor: tm.vec2):
        """
        Вычисляет состояние сцены; предназначен для переопределения в подклассах
        Аргументы:
            t (float): Текущее время в секундах
            cursor (tm.vec2): Текущая позиция курсора
        """
        pass

    @ti.func
    def main_image(self, uv, t, cursor):
        """
        Основная функция для отрисовки одного пикселя.
        Аргументы:
            uv (tm.vec2): Координаты пикселя в пространстве сцены
            t (float): Прошедшее время
            cursor (tm.vec2): Текущие координаты курсора

        Возвращает:
            tm.vec3: Вычисленный цвет для пикселя
        """
        col = tm.vec3(0.)
        col.rg = uv + 0.5
        return col

    @ti.kernel
    def render(self, t: ti.f32, cursor: tm.vec2):
        """
        Осуществляет рендеринг сцены в буфер пикселей
        Аргументы:
            t (float): Текущее время
            cursor (tm.vec2): Позиция курсора
        """
        for fragCoord in ti.grouped(self.pixels):
            uv = (fragCoord - 0.5 * self.resf) / self.resf.y
            col = self.main_image(uv, t, cursor)
            if self.gamma > 0:
                col = tm.clamp(col ** (1 / self.gamma), 0., 1.)
            self.pixels[fragCoord] = col

    def main_loop(self):
        """
         Запускает основной цикл рендеринга для шейдера
        """
        gui = ti.GUI(self.title, res=self.res, fast_gui=True)
        start = time.time()

        self.init()
        while gui.running:
            if gui.get_event(ti.GUI.PRESS):
                if gui.event.key == ti.GUI.ESCAPE:
                    break

            t = time.time() - start
            cursor = gui.get_cursor_pos()
            self.calculate(t, cursor)
            self.render(t, cursor)
            gui.set_image(self.pixels)
            gui.show()

        gui.close()

@ti.data_oriented
class SDBase:
    """
    Абстрактный базовый класс для объектов, вычисляющих SDF
    """
    @ti.func
    def calc_distance(self, uv: tm.vec2, t: ti.f32):
        """
        Абстрактный метод для вычисления расстояния от точки до поверхности объекта
        Аргументы:
            uv (tm.vec2): Позиция точки
            t (float): Параметр времени

        Возвращает:
            float: Расстояние от точки до объекта
        """
        raise NotImplementedError()


class SDFShader(BaseShader):
    """
    Шейдер, предназначенный для визуализации объектов
    Аргументы:
        sdf (SDBase): Объект, предоставляющий расчеты SDF
        smooth (float): Параметр, контролирующий гладкость границ объекта
        scale (float): Коэффициент масштабирования координат в сцен
        color (tm.vec3): Основной цвет объекта
        bgcolor (tm.vec3): Цвет фона сцены
        title (str): Заголовок окна
        res (Optional[Tuple[int, int]]): Разрешение рендеринга
        gamma (float): Значение гамма-коррекции
    """
    def __init__(
            self_inst,
            sdf: SDBase,
            smooth: ti.f32 = 0.005,
            scale: ti.f32 = 1.0,
            color: tm.vec3 = white,
            bgcolor: tm.vec3 = orange, # Изменено на оранжевый
            title: str = "SDF simple shader",
            res: Optional[Tuple[int, int]] = None,
            gamma: float = 2.2,
    ):
        super().__init__(title, res=res, gamma=gamma)
        self_inst.sdf = sdf
        self_inst.smooth = smooth
        self_inst.scale = scale
        self_inst.color = color
        self_inst.bgcolor = bgcolor


    @ti.kernel
    def render(self_inst, t: ti.f32, cursor: tm.vec2, visible: ti.i32):
        """
        Рендерит сцену, учитывая видимость объекта

        Аргументы:
            t (float): Время
            cursor (tm.vec2): Позиция курсора
            visible (int): Флаг видимости (1 - видимый, 0 - скрытый)
        """
        for fragCoord in ti.grouped(self_inst.pixels):
            uv = (fragCoord - 0.5 * self_inst.resf) / self_inst.resf.y
            col = self_inst.bgcolor
            if visible == 1:
                col = self_inst.main_image(uv, t, cursor)
            self_inst.pixels[fragCoord] = col

    def main_loop(self):
        """
        Выполняет основной цикл рендеринга объекта SDF, включая переключение видимости
        """
        gui = ti.GUI(self.title, res=self.res, fast_gui=True)
        start = time.time()
        self.init()

        while gui.running:
            if gui.get_event(ti.GUI.PRESS):
                if gui.event.key == ti.GUI.ESCAPE:
                    break
                if gui.event.key == 'd':
                    self.visible = not self.visible

            t = time.time() - start
            cursor = gui.get_cursor_pos()
            self.calculate(t, cursor)
            self.render(t, cursor, int(self.visible))
            gui.set_image(self.pixels)
            gui.show()

        gui.close()

    @ti.func
    def main_image(self_inst, uv: tm.vec2, t: ti.f32, cursor: tm.vec2):
        """
        Основная функция для рендеринга сцены SDF
        Аргументы:
            uv (tm.vec2): Координаты пикселя
            t (float): Текущее время
            cursor (tm.vec2): Позиция курсора
        Возвращает:
            tm.vec3: Вычисленный цвет для пикселя
        """
        uv *= self_inst.scale
        d_body, d_limbs, d_eyes, d_head_only, d_shell_only = self_inst.sdf.calc_distance(uv, t) # Retrieve individual distances

        col = self_inst.bgcolor
        alpha_limbs = tm.smoothstep(self_inst.smooth, 0.0, d_limbs)
        col = tm.mix(col, self_inst.color_limbs, alpha_limbs)

        alpha_head = tm.smoothstep(self_inst.smooth, 0.0, d_head_only)
        col = tm.mix(col, self_inst.color_head, alpha_head)

        alpha_shell = tm.smoothstep(self_inst.smooth, 0.0, d_shell_only)
        col = tm.mix(col, self_inst.color_shell, alpha_shell)

        alpha_eyes = tm.smoothstep(self_inst.smooth, 0.0, d_eyes)
        col = tm.mix(col, self_inst.color_eyes, alpha_eyes)

        return col


LENGTHS_1 = (0.1,) * 10


@ti.data_oriented
class Spine:
    """
    Управляет моделью позвоночника, представляющей собой цепь соединенных узлов
    Аргументы:
        lengths (np.ndarray): Массив длин между последовательными узлами
        head (tm.vec2): Начальная позиция первого  узла
        align (tm.vec2): Начальное направление выравнивания для размещения узлов
    """
    def __init__(
            self,
            lengths: np.ndarray = LENGTHS_1,
            head: tm.vec2 = tm.vec2(0.0, 0.0),
            align: tm.vec2 = tm.vec2(1.0, 0.0),
    ):
        n = len(lengths) + 1
        assert n > 1, "Позвоночник должен содержать как минимум 2 узла"
        self.n = n
        self.lengths = to_field(lengths)
        self.nodes = ti.Vector.field(2, dtype=ti.f32, shape=n)
        self.links = ti.Vector.field(2, dtype=ti.f32, shape=n - 1)
        self.normals = ti.Vector.field(2, dtype=ti.f32, shape=n - 1)
        self.curvature = ti.field(dtype=ti.f32, shape=n - 2)
        self.head = head
        self.align = align

    @ti.func
    def place_head(self, head: tm.vec2):
        """
        Устанавливает позицию головного  узла позвоночника
        Аргументы:
            head (tm.vec2): Новая позиция для головного узла
        """
        self.nodes[0] = head

    @ti.func
    def place_nodes(self):
        """
        Располагает все узлы позвоночника вдоль текущего направления выравнивания
        """
        for i in ti.static(range(1, self.n)):
            self.nodes[i] = self.nodes[i - 1] + self.lengths[i - 1] * self.align

    @ti.func
    def update_nodes(self):
        """
        Обновляет позиции узлов позвоночника, нормали связей и кривизну
        """
        for i in ti.static(range(1, self.n)):
            delta = tm.normalize(self.nodes[i] - self.nodes[i - 1])
            self.nodes[i] = self.nodes[i - 1] + delta * self.lengths[i - 1]

        for i in ti.static(range(self.n - 1)):
            link = tm.normalize(self.nodes[i] - self.nodes[i + 1])
            self.links[i] = link
            self.normals[i] = tm.vec2(-link.y, link.x)

        for i in ti.static(range(self.n - 2)):
            s = tm.cross(self.links[i], self.links[i + 1])
            dot = self.links[i] @ self.links[i + 1]
            self.curvature[i] = s * dot

    @ti.func
    def move_to(self, target: tm.vec2, speed: ti.f32):
        """
        Перемещает голову позвоночника к указанной цели

        Аргументы:
            target (tm.vec2): Целевое местоположение
            speed (float): Скорость движения, пропорциональная расстоянию
        """
        head_pos = self.nodes[0]
        dir_to_target = target - head_pos
        dist = dir_to_target.norm()
        max_step = dist * speed
        if dist > 1e-5:
            dir_to_target = dir_to_target.normalized()
            new_head = head_pos + dir_to_target * max_step
            self.place_head(new_head)
            self.update_nodes()


@ti.data_oriented
class SDSpine(Spine, SDBase):
    """
    Реализация позвоночника

    Аргументы:
        lengths (np.ndarray): Длины между узлами позвоночника
        head (tm.vec2): Начальная позиция головного узла
        align (tm.vec2): Начальное направление выравнивания
        r (float): Радиус отдельных узлов
        w (float): Ширина соединений между узлами
        g (float): Длина нормалей для связей
    """
    def __init__(
            self,
            lengths: np.ndarray = LENGTHS_1,
            head: tm.vec2 = tm.vec2(0.0, 0.0),
            align: tm.vec2 = tm.vec2(1.0, 0.0),
            r: ti.f32 = 0.1,
            w: ti.f32 = 0.01,
            g: ti.f32 = 0.05,
    ):
        super().__init__(lengths=lengths, head=head, align=align)
        self.r = r
        self.w = w
        self.g = g

    @ti.func
    def calc_distance(self, uv: tm.vec2, t: ti.f32):
        """
        Вычисляет знаковое расстояние от точки до позвоночника
        Аргументы:
            uv (tm.vec2): Позиция точки запроса
            t (float): Параметр времени

        Возвращает:
            float: Минимальное знаковое расстояние до позвоночника
        """
        d = LARGE_DIST
        for i in ti.static(range(self.n)):
            d = min(d, sd_circle(uv - self.nodes[i], self.r))

        for j in ti.static(range(self.n - 1)):
            d = min(d, sd_segment(uv, self.nodes[j], self.nodes[j + 1]) - self.w)
            center = (self.nodes[j] + self.nodes[j + 1]) * 0.5
            left = center + self.g * self.normals[j]
            right = center - self.g * self.normals[j]
            d = min(d, sd_segment(uv, left, right) - self.w)
        return d


CHAIN_TURTLE = np.array([3.0, 2.5, 2.0, 1.5, 1.0, 0.5]) * 0.03
LENGTHS_TURTLE = (0.05,) * (len(CHAIN_TURTLE) - 1)

LIMBS_IDX_TURTLE = (2, 4) # Индексы для крепления лапок к сегментам
LIMBS_LEN_TURTLE = np.array([3.0, 5.0])
LIMBS_ANG_TURTLE = np.array([np.pi / 8, -np.pi / 8])
HINGE_ANGLES_TURTLE = np.array([np.pi / 6, np.pi / 6])

@ti.data_oriented
class SDAnimal(SDSpine):
    """
    Класс, реализующий визуализацию черепахи с головой, панцирем, глазами и конечностями

    Аргументы:
        lengths (np.ndarray): Длины сегментов позвоночника
        radii (np.ndarray): Радиусы для каждого узла позвоночника
        head (tm.vec2): Начальная позиция головы
        align (tm.vec2): Направление выравнивания
        limbs_idx (np.ndarray): Индексы узлов позвоночника, к которым крепятся конечности
        limbs_len (np.ndarray): Длины конечностей
        limbs_ang (np.ndarray): Углы крепления конечностей
        hinge_angle (np.ndarray): Углы сочленений конечностей
        body_smooth (float): Коэффициент сглаживания формы тела
        damping (float): Коэффициент затухания
        eye_pos (tm.vec2): Смещение глаз относительно головы
    """
    def __init__(
            self,
            lengths: np.ndarray = LENGTHS_TURTLE,
            radii: np.ndarray = CHAIN_TURTLE,
            head: tm.vec2 = tm.vec2(0.0, 0.0),
            align: tm.vec2 = tm.vec2(1.0, 0.0),
            limbs_idx: np.ndarray = LIMBS_IDX_TURTLE,
            limbs_len: np.ndarray = LIMBS_LEN_TURTLE,
            limbs_ang: np.ndarray = LIMBS_ANG_TURTLE,
            hinge_angle: np.ndarray = HINGE_ANGLES_TURTLE,
            body_smooth: ti.f32 = 0.1,
            damping: ti.f32 = 0.98,
            eye_pos: tm.vec2 = tm.vec2(0.015, -0.04),
    ):
        super().__init__(lengths, head=head, align=align)
        assert len(radii) == self.n, "Радиус должен быть определен для каждого узла"
        self.radii = to_field(radii)
        self.limbs_idx = to_field(limbs_idx, nptype=np.int32, titype=ti.i32)
        self.limbs_len = to_field(limbs_len)
        self.limbs_ang = to_field(limbs_ang)
        self.hinge_angles = to_field(hinge_angle)
        self.body_smooth = body_smooth
        self.damping = damping
        self.eye_pos = eye_pos

    @ti.func
    def calc_distance(self, uv: tm.vec2, t: ti.f32) -> ti.f32:
        """
        Вычисляет знаковое расстояние от точки до различных частей существа: тела, конечностей и глаз
        Аргументы:
            uv (tm.vec2): Координаты точки запроса
            t (float): Параметр времени

        Возвращает:
            Tuple[float, float, float, float, float]: Знаковые расстояния до объединенного тела, конечностей, глаз, только головы и только панциря
        """
        d = LARGE_DIST
        d_limbs = LARGE_DIST
        d_eyes = LARGE_DIST
        d_head_only = LARGE_DIST
        d_shell_only = LARGE_DIST # Для отдельного цвета панциря

        # Тело черепахи
        head_node = self.nodes[0]

        shell_node_idx = min(2, self.n - 1)
        shell_node = self.nodes[shell_node_idx]


        # Голова
        head_radius = self.radii[0] * 0.9
        d_head_only = sd_circle(uv - head_node, head_radius)

        # Тело/панцирь
        shell_radius = self.radii[shell_node_idx] * 2.0
        d_shell_only = sd_circle(uv - shell_node, shell_radius)

        # Объединяем голову и панцирь
        d = smoothmin(d_head_only, d_shell_only, self.body_smooth * 2.0)

        for j in ti.static(range(self.limbs_idx.shape[0])):
            i = self.limbs_idx[j]
            limb_len = self.limbs_len[j]
            a = self.nodes[i]

            osc_angle = 0.1 * tm.exp(-0.01 * t) * tm.sin(t * 2.0 + j)

            for s in ti.static((1, -1)):
                b1 = a + s * self.normals[i] * self.radii[i] * limb_len * 0.5
                v1 = rot(-s * (self.limbs_ang[j] + osc_angle)) @ (b1 - a)
                b1 = a + v1
                cur_d = sd_segment(uv, a, b1) - 0.02
                d_limbs = ti.min(d_limbs, cur_d)

                b2 = b1 + s * self.normals[i] * self.radii[i] * limb_len * 0.5
                v2 = rot(-s * (self.limbs_ang[j] + osc_angle + self.hinge_angles[j])) @ (b2 - b1)
                b2 = b1 + v2
                cur_d = sd_segment(uv, b1, b2) - 0.02
                d_limbs = ti.min(d_limbs, cur_d)

        eye_radius = 0.01

        head_pos_for_eyes = self.nodes[0]

        head_normal = self.align

        if self.n > 1:
            head_normal = tm.normalize(self.nodes[0] - self.nodes[1])

        rotation_angle = tm.atan2(head_normal.y, head_normal.x)
        rotation_matrix = rot(rotation_angle)
        eye_left_local_pos = tm.vec2(-self.eye_pos.y, self.eye_pos.x)
        eye_right_local_pos = tm.vec2(-self.eye_pos.y, -self.eye_pos.x)

        eye_left_center = head_pos_for_eyes + rotation_matrix @ eye_left_local_pos
        eye_right_center = head_pos_for_eyes + rotation_matrix @ eye_right_local_pos

        d_left = sd_circle(uv - eye_left_center, eye_radius)
        d_right = sd_circle(uv - eye_right_center, eye_radius)
        d_lr = tm.min(d_left, d_right)
        d_eyes = tm.min(d_eyes, d_lr)

        return d, d_limbs, d_eyes, d_head_only, d_shell_only


if __name__ == "__main__":
    ti.init(arch=ti.opengl)

    animal = SDAnimal(body_smooth=0.1)

    class SpineShader(SDFShader):
        """
        Шейдер для визуализации позвоночного существа

        Аргументы:
            spine (SDSpine): Объект "позвоночника" для визуализации.
            smooth (float): Плавность границ.
            scale (float): Масштаб сцены.
            color (tm.vec3): Цвет основного тела.
            color_eyes (tm.vec3): Цвет глаз.
            color_limbs (tm.vec3): Цвет конечностей.
            bgcolor (tm.vec3): Цвет фона.
            title (str): Заголовок окна.
            res (Optional[Tuple[int, int]]): Разрешение окна.
            gamma (float): Гамма-коррекция.
        """
        def __init__(
                self,
                spine: SDSpine,
                smooth: ti.f32 = 0.005,
                scale: ti.f32 = 1.0,
                color: tm.vec3 = black,
                color_eyes: tm.vec3 = white,
                color_limbs: tm.vec3 = black,
                bgcolor: tm.vec3 = orange,
                title: str = "turtle",
                res: Optional[Tuple[int, int]] = None,
                gamma: float = 2.2,
        ):
            super().__init__(
                spine,
                smooth=smooth,
                scale=scale,
                color=color,
                bgcolor=bgcolor,
                title=title,
                res=res,
                gamma=gamma,
            )
            self.spine = spine
            self.color_eyes = color_eyes
            self.color_limbs = color_limbs
            # Добавляем цвета для головы и панциря
            self.color_head = black
            self.color_shell = green


        @ti.kernel
        def init(self):
            """
            Инициализирует расположение узлов позвоночника
            """
            self.spine.place_nodes()

        @ti.kernel
        def calculate(self, t: ti.f32, cursor: tm.vec2):
            """
            Обновляет положение позвоночника в направлении курсора

            Аргументы:
                t (float): Время.
                cursor (tm.vec2): Позиция курсора.
            """
            self.spine.move_to(cursor, speed=0.2)  # Следование за курсором (с ускорением)

        @ti.func
        def main_image(self, uv: tm.vec2, t: ti.f32, cursor: tm.vec2):
            """
            Основной метод отрисовки
            Аргументы:
                uv (tm.vec2): Координаты пикселя.
                t (float): Время.
                cursor (tm.vec2): Позиция курсора.

            Возвращает:
                tm.vec3: Цвет пикселя.
            """
            uv *= self.scale
            d_body, d_limbs, d_eyes, d_head_only, d_shell_only = self.sdf.calc_distance(uv, t)
            col = self.bgcolor

            # Лапки (черные)
            alpha_limbs = tm.smoothstep(self.smooth, 0.0, d_limbs)
            col = tm.mix(col, self.color_limbs, alpha_limbs)

            # Голова (черная)
            alpha_head = tm.smoothstep(self.smooth, 0.0, d_head_only)
            col = tm.mix(col, self.color_head, alpha_head)

            # Панцирь (зеленый)
            alpha_shell = tm.smoothstep(self.smooth, 0.0, d_shell_only)
            col = tm.mix(col, self.color_shell, alpha_shell)

            # Глаза (белые)
            alpha_eyes = tm.smoothstep(self.smooth, 0.0, d_eyes)
            col = tm.mix(col, self.color_eyes, alpha_eyes)

            return col

    shader = SpineShader(animal, scale=2)
    shader.main_loop()