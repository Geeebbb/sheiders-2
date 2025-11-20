"""
В этом коде я создала насекомое
и реализовала
1)Следование за указателем мыши (1б - с запозданием)
2)Ограничение углов между сегментами:
3)Растяжение/сжатие сегментов
4)Подвижность конечностей
5)Цветное отображение
6) а также фоновый градиент
"""


from typing import Tuple, Type, Optional
import taichi as ti
import taichi.math as tm
import time
import numpy as np

MAX_DISTANCE = 1000.0
deep_shade = tm.vec3(0.0, 0.0, 0.0)
bright_accent = tm.vec3(1.0, 0.5, 0.0)
mid_tone = tm.vec3(0.5)
pure_light = tm.vec3(1.0)
dawn_yellow = tm.vec3(1.0, 1.0, 0.0)
sunset_red = tm.vec3(1.0, 0.0, 0.0)


@ti.func
def calculate_ellipse_sdf(point_coords, radii):
    """
    Вычисляет функцию знакового расстояния
    Аргументы:
        point_coords (tm.vec2): Координаты точки, для которой вычисляется расстояние
        radii (tm.vec2): Радиусы эллипса (rx, ry)
    Возвращает:
        float: Расстояние от точки до эллипсоподобной формы
    """
    k1_vec = tm.vec2(abs(point_coords.x), abs(point_coords.y)) - radii
    k2_vec = tm.vec2(max(k1_vec.x, 0.0), max(k1_vec.y, 0.0))
    return k2_vec.norm() + min(0.0, max(k1_vec.x, k1_vec.y))


@ti.func
def calculate_segment_sdf(point_coords, start_pt, end_pt):
    """
    Вычисляет функцию знакового расстояния от точки до отрезка
    Аргументы:
        point_coords (tm.vec2): Координаты точки, для которой вычисляется расстояние
        start_pt (tm.vec2): Координаты начальной точки отрезка
        end_pt (tm.vec2): Координаты конечной точки отрезка
    Возвращает:
        float: Расстояние от точки до отрезка линии
    """
    vec_pa = point_coords - start_pt
    vec_ba = end_pt - start_pt
    h_val = tm.clamp((vec_pa @ vec_ba) / (vec_ba @ vec_ba), 0.0, 1.0)
    return (vec_pa - vec_ba * h_val).norm()


@ti.func
def blend_sdfs_smoothly(val_a, val_b, factor):
    """
    Плавно смешивает два поля расстояний
    Аргументы:
        val_a (float): Первое значение поля расстояний
        val_b (float): Второе значение поля расстояний
        factor (float): Коэффициент сглаживания
    Возвращает:
        float: Смешанное значение поля расстояний
    """
    h_blend = max(factor - abs(val_a - val_b), 0.0) / factor
    return min(val_a, val_b) - h_blend * h_blend * factor * 0.25


@ti.func
def create_rotation_matrix_2d(angle_rad):
    """
    2D матрица вращения
    Аргументы:
        angle_rad (float): Угол вращения

    Возвращает:
        tm.mat2: 2D матрица вращения
    """
    cosine = ti.cos(angle_rad)
    sine = ti.sin(angle_rad)
    return tm.mat2([cosine, -sine], [sine, cosine])


def convert_numpy_to_ti_field(data_array: np.ndarray, np_type: Type = np.float32,
                              ti_type: Type = ti.f32) -> ti.ScalarField:
    """
    Преобразует массив NumPy в поле Taichi
    Аргументы:
        data_array (np.ndarray): Входной массив
        np_type (Type): Тип данных NumPy для преобразования
        ti_type (Type): Тип данных Taichi для поля
    Возвращает:
        ti.ScalarField: Поле Taichi, созданное из массива
    """
    np_arr = np.array(data_array, dtype=np_type)
    ti_field = ti.field(ti_type, shape=np_arr.size)
    ti_field.from_numpy(np_arr)
    return ti_field


@ti.data_oriented
class RendererBase:
    """
    Базовый класс для всех рендереров
    """

    def __init__(self, canvas_name: str, dimensions: Optional[Tuple[int, int]] = None, color_gamma: float = 2.2):
        self.is_visible = True
        self.canvas_name = canvas_name
        self.canvas_dims = dimensions if dimensions is not None else (1000, 1000)
        self.render_resolution = tm.vec2(*self.canvas_dims)
        self.pixel_buffer = ti.Vector.field(3, dtype=ti.f32, shape=self.canvas_dims)
        self.color_gamma = color_gamma

    @ti.kernel
    def setup_scene(self):
        """
        Метод для инициализации сцены перед рендерингом
        """
        pass

    @ti.kernel
    def update_simulation(self, current_time: ti.f32, pointer_coords: tm.vec2):
        """
        Метод для обновления динамики симуляции
        Должен быть переопределен в дочерних классах
        Аргументы:
            current_time (ti.f32): Текущее время симуляции
            pointer_coords (tm.vec2): Координаты указателя мыши
        """
        pass

    @ti.func
    def get_pixel_color(self, normalized_coords, current_time, pointer_coords):
        """
        Вычисляет цвет пикселя на основе его нормализованных координат
        Аргументы:
            normalized_coords (tm.vec2): Нормализованные координаты пикселя
            current_time (ti.f32): Текущее время
            pointer_coords (tm.vec2): Координаты указателя мыши
        Возвращает:
            tm.vec3: Цветовое значение RGB для пикселя
        """
        color_val = tm.vec3(0.)
        color_val.rg = normalized_coords + 0.5
        return color_val

    @ti.kernel
    def render_frame(self, current_time: ti.f32, pointer_coords: tm.vec2):
        """
        Основной метод рендеринга, который итерирует по пикселям и устанавливает их цвет
        Аргументы:
            current_time (ti.f32): Текущее время симуляции
            pointer_coords (tm.vec2): Координаты указателя мыши
        """
        for pixel_loc in ti.grouped(self.pixel_buffer):
            normalized_uv = (pixel_loc - 0.5 * self.render_resolution) / self.render_resolution.y
            pixel_hue = self.get_pixel_color(normalized_uv, current_time, pointer_coords)
            if self.color_gamma > 0:
                pixel_hue = tm.clamp(pixel_hue ** (1 / self.color_gamma), 0., 1.)
            self.pixel_buffer[pixel_loc] = pixel_hue

    def start_rendering_loop(self):
        """
        Запускает цикл рендеринга
        """
        display_gui = ti.GUI(self.canvas_name, res=self.canvas_dims, fast_gui=True)
        start_moment = time.time()

        self.setup_scene()
        while display_gui.running:
            if display_gui.get_event(ti.GUI.PRESS):
                if display_gui.event.key == ti.GUI.ESCAPE:
                    break

            elapsed_time = time.time() - start_moment
            mouse_pos = display_gui.get_cursor_pos()
            self.update_simulation(elapsed_time, mouse_pos)
            self.render_frame(elapsed_time, mouse_pos)
            display_gui.set_image(self.pixel_buffer)
            display_gui.show()

        display_gui.close()


@ti.data_oriented
class DistanceFieldGeneratorBase:
    """
    Базовый класс для всех генераторов полей расстояний
    """

    @ti.func
    def query_distance(self, point_coords: tm.vec2, current_time: ti.f32):
        """
        Запрашивает расстояние от заданной точки до формы, определяемой полем расстояний
        Аргументы:
            point_coords (tm.vec2): Координаты точки
            current_time (ti.f32): Текущее время
        Вызывает:
            NotImplementedError: Если метод не переопределен
        """
        raise NotImplementedError()


class SDFRenderer(RendererBase):
    """
    Визуализатор SDF, который отображает поля расстояний
    """

    def __init__(self, field_object: DistanceFieldGeneratorBase, smooth_factor: ti.f32 = 0.005,
                 display_scale: ti.f32 = 1.0,
                 object_hue: tm.vec3 = pure_light, canvas_name: str = "SDF Visualizer",
                 dimensions: Optional[Tuple[int, int]] = None, color_gamma: float = 2.2):
        super().__init__(canvas_name, dimensions=dimensions, color_gamma=color_gamma)
        self.field_object = field_object
        self.smooth_factor = smooth_factor
        self.display_scale = display_scale
        self.object_hue = object_hue

    @ti.kernel
    def render_frame(self, current_time: ti.f32, pointer_coords: tm.vec2, render_active: ti.i32):
        """
        Метод рендеринга кадра для визуализатора SDF, включающий фоновый градиен

        Аргументы:
            current_time (ti.f32): Текущее время
            pointer_coords (tm.vec2): Координаты указателя мыши
            render_active (ti.i32): Флаг, указывающий, активен ли рендеринг
        """
        for pixel_loc in ti.grouped(self.pixel_buffer):
            normalized_uv = (pixel_loc - 0.5 * self.render_resolution) / self.render_resolution.y
            bg_gradient_hue = tm.mix(dawn_yellow, sunset_red, (normalized_uv.y + 0.5) / 1.0)

            pixel_hue = bg_gradient_hue
            if render_active == 1:
                pixel_hue = self.get_pixel_color(normalized_uv, current_time, pointer_coords)
            self.pixel_buffer[pixel_loc] = pixel_hue

    def start_rendering_loop(self):
        """
        Запускает цикл рендеринга для SDF визуализатора
        """
        display_gui = ti.GUI(self.canvas_name, res=self.canvas_dims, fast_gui=True)
        start_moment = time.time()
        self.setup_scene()

        while display_gui.running:
            if display_gui.get_event(ti.GUI.PRESS):
                if display_gui.event.key == ti.GUI.ESCAPE:
                    break
                if display_gui.event.key == 'd':
                    self.is_visible = not self.is_visible

            elapsed_time = time.time() - start_moment
            mouse_pos = display_gui.get_cursor_pos()
            self.update_simulation(elapsed_time, mouse_pos)
            self.render_frame(elapsed_time, mouse_pos, int(self.is_visible))
            display_gui.set_image(self.pixel_buffer)
            display_gui.show()

    @ti.func
    def get_pixel_color(self, normalized_coords: tm.vec2, current_time: ti.f32, pointer_coords: tm.vec2):
        """
        Вычисляет итоговый цвет пикселя, комбинируя фон и объект SDF

        Аргументы:
            normalized_coords (tm.vec2): Нормализованные координаты пикселя
            current_time (ti.f32): Текущее время
            pointer_coords (tm.vec2): Координаты указателя мыши

        Возвращает:
            tm.vec3: Итоговый цветовое значение
        """
        normalized_coords *= self.display_scale
        main_form_dist, limb_dist, ocular_dist = self.field_object.query_distance(normalized_coords, current_time)
        gradient_factor = (normalized_coords.y + 0.5) / 1.0
        gradient_factor = tm.clamp(gradient_factor, 0.0, 1.0)
        final_hue = tm.mix(dawn_yellow, sunset_red, gradient_factor)

        limb_alpha = tm.smoothstep(self.smooth_factor, 0.0, limb_dist)
        final_hue = tm.mix(final_hue, deep_shade, limb_alpha)
        main_form_alpha = tm.smoothstep(self.smooth_factor, 0.0, main_form_dist)
        final_hue = tm.mix(final_hue, self.object_hue, main_form_alpha)

        return final_hue

CORE_SEGMENT_SIZES = np.array([1.2, 1.8, 2.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 1.5, 1.2, 1.0, 1.2, 1.5,
                               14.5, 14.0, 13.5, 13.0, 12.5, 11.0, 9.0, 7.0]) * 0.015
CORE_CONNECT_LENGTHS = (0.025,) * (len(CORE_SEGMENT_SIZES) - 1)

total_core_segments = len(CORE_CONNECT_LENGTHS) + 1
limb_pair_count = 8
segment_interval = total_core_segments // (limb_pair_count + 1)
LIMB_ANCHOR_INDICES = [0]
for i in range(1, limb_pair_count + 1):
    LIMB_ANCHOR_INDICES.append(i * segment_interval)
LIMB_ANCHOR_INDICES = np.array(LIMB_ANCHOR_INDICES)

LIMB_EXTENT_VALS = np.linspace(2.5, 1.2, len(LIMB_ANCHOR_INDICES))
LIMB_EXTENT_VALS[0] = 10.0  # Antenna length
LIMB_BASE_ANGLES = -np.linspace(np.pi / 8, np.pi / 8, len(LIMB_ANCHOR_INDICES))
LIMB_BASE_ANGLES[0] = np.pi / 2  # Antenna angle
JOINT_BEND_ANGLES = np.linspace(np.pi / 3.5, np.pi / 1.8, len(LIMB_ANCHOR_INDICES))


@ti.data_oriented
class SegmentedChain:
    """
    Представляет собой сегментированную структуру, такую как цепь или позвоночник,
    с возможностью управления ее движением и формой
    """

    def __init__(self, connection_lengths: np.ndarray = CORE_CONNECT_LENGTHS,
                 origin_point: tm.vec2 = tm.vec2(0.0, 0.0),
                 initial_heading: tm.vec2 = tm.vec2(1.0, 0.0)):
        num_segments = len(connection_lengths) + 1
        self.num_parts = num_segments
        self.part_lengths = convert_numpy_to_ti_field(connection_lengths)
        self.pivot_points = ti.Vector.field(2, dtype=ti.f32, shape=num_segments)
        self.segment_vectors = ti.Vector.field(2, dtype=ti.f32, shape=num_segments - 1)
        self.normal_vectors = ti.Vector.field(2, dtype=ti.f32, shape=num_segments - 1)
        self.curvature_vals = ti.field(dtype=ti.f32, shape=num_segments - 2)
        self.origin_point = origin_point
        self.initial_heading = initial_heading

    @ti.func
    def set_head_position(self, new_origin: tm.vec2):
        """
        Устанавливает позицию головы

        Аргументы:
            new_origin (tm.vec2): Новые координаты для головы
        """
        self.pivot_points[0] = new_origin

    @ti.func
    def initialize_positions(self):
        """
        Инициализирует начальные позиции всех сегментов цепи на основе начального направления и длин
        """
        for i in ti.static(range(1, self.num_parts)):
            self.pivot_points[i] = self.pivot_points[i - 1] + self.part_lengths[i - 1] * self.initial_heading

    @ti.func
    def update_part_geometry(self):
        """
        Обновляет геометрию цепи, пересчитывая позиции сегментов, векторы сегментов,
        нормальные векторы и значения кривизн
        """
        for i in ti.static(range(1, self.num_parts)):
            direction_vec = tm.normalize(self.pivot_points[i] - self.pivot_points[i - 1])
            self.pivot_points[i] = self.pivot_points[i - 1] + direction_vec * self.part_lengths[i - 1]

        for i in ti.static(range(self.num_parts - 1)):
            link_direction = tm.normalize(self.pivot_points[i] - self.pivot_points[i + 1])
            self.segment_vectors[i] = link_direction
            self.normal_vectors[i] = tm.vec2(-link_direction.y, link_direction.x)

        for i in ti.static(range(self.num_parts - 2)):
            cross_product = tm.cross(self.segment_vectors[i], self.segment_vectors[i + 1])
            dot_product = self.segment_vectors[i] @ self.segment_vectors[i + 1]
            self.curvature_vals[i] = cross_product * dot_product

    @ti.func
    def guide_to_target(self, target_coords: tm.vec2, movement_factor: ti.f32):
        """
        Направляет голову цепи к целевым координатам с заданным коэффициентом движения

        Аргументы:
            target_coords (tm.vec2): Целевые координаты, к которым движется голова
            movement_factor (ti.f32): Коэффициент, определяющий скорость движения
        """
        current_head = self.pivot_points[0]
        vec_to_target = target_coords - current_head
        dist_to_target = vec_to_target.norm()
        step_increment = dist_to_target * movement_factor
        if dist_to_target > 1e-5:
            vec_to_target = vec_to_target.normalized()
            new_head_pos = current_head + vec_to_target * step_increment
            self.set_head_position(new_head_pos)
            self.update_part_geometry()


@ti.data_oriented
class OrganismCore(SegmentedChain, DistanceFieldGeneratorBase):
    """
    Представляет ядро организма
    """

    def __init__(self, segment_lengths: np.ndarray = CORE_CONNECT_LENGTHS,
                 origin_point: tm.vec2 = tm.vec2(0.0, 0.0),
                 initial_heading: tm.vec2 = tm.vec2(1.0, 0.0),
                 part_radius: ti.f32 = 0.1,
                 connector_width: ti.f32 = 0.01,
                 normal_line_length: ti.f32 = 0.05):
        super().__init__(connection_lengths=segment_lengths, origin_point=origin_point, initial_heading=initial_heading)
        self.part_radius = part_radius
        self.connector_width = connector_width
        self.normal_line_length = normal_line_length

    @ti.func
    def query_distance(self, point_coords: tm.vec2, current_time: ti.f32):
        """
        Вычисляет расстояние от точки до формы ядра организма

        Аргументы:
            point_coords (tm.vec2): Координаты точки, для которой вычисляется расстояние
            current_time (ti.f32): Текущее время

        Возвращает:
            float: Расстояние от точки до ядра организма
        """
        dist_val = MAX_DISTANCE
        for i in ti.static(range(self.num_parts)):
            dist_val = min(dist_val, calculate_ellipse_sdf(point_coords - self.pivot_points[i],
                                                           tm.vec2(self.part_radius * 1.5, self.part_radius * 0.8)))

        for j in ti.static(range(self.num_parts - 1)):
            dist_val = min(dist_val, calculate_segment_sdf(point_coords, self.pivot_points[j],
                                                           self.pivot_points[j + 1]) - self.connector_width)
            mid_location = (self.pivot_points[j] + self.pivot_points[j + 1]) * 0.5
            left_point = mid_location + self.normal_line_length * self.normal_vectors[j]
            right_point = mid_location - self.normal_line_length * self.normal_vectors[j]
            dist_val = min(dist_val,
                           calculate_segment_sdf(point_coords, left_point, right_point) - self.connector_width)
        return dist_val


@ti.data_oriented
class DynamicOrganism(OrganismCore):
    """
    Расширяет OrganismCore, добавляя конечности и сенсоры,
    а также управляя их динамикой и анимацией.
    """

    def __init__(self, segment_lengths: np.ndarray = CORE_CONNECT_LENGTHS,
                 part_radii_list: np.ndarray = CORE_SEGMENT_SIZES,
                 origin_point: tm.vec2 = tm.vec2(0.0, 0.0),
                 initial_heading: tm.vec2 = tm.vec2(1.0, 0.0),
                 limb_anchor_indices: np.ndarray = LIMB_ANCHOR_INDICES,
                 limb_segment_lengths: np.ndarray = LIMB_EXTENT_VALS,
                 limb_base_angles: np.ndarray = LIMB_BASE_ANGLES,
                 hinge_flex_angles: np.ndarray = JOINT_BEND_ANGLES,
                 form_smoothness: ti.f32 = 0.1,
                 movement_damp: ti.f32 = 0.95,
                 vision_sensor_pos: tm.vec2 = tm.vec2(0.06, 0.0)):

        super().__init__(segment_lengths, origin_point=origin_point, initial_heading=initial_heading)
        self.part_radii_list = convert_numpy_to_ti_field(part_radii_list)
        self.limb_anchor_indices = convert_numpy_to_ti_field(limb_anchor_indices, np_type=np.int32, ti_type=ti.i32)
        self.limb_segment_lengths = convert_numpy_to_ti_field(limb_segment_lengths)
        self.limb_base_angles = convert_numpy_to_ti_field(limb_base_angles)
        self.hinge_flex_angles = convert_numpy_to_ti_field(hinge_flex_angles)
        self.form_smoothness = form_smoothness
        self.movement_damp = movement_damp
        self.vision_sensor_pos = vision_sensor_pos

    @ti.func
    def query_distance(self, point_coords: tm.vec2, current_time: ti.f32):
        """
        Вычисляет три поля расстояний: для основного тела, конечностей и сенсоров
        Аргументы:
            point_coords (tm.vec2): Координаты точки, для которой вычисляется расстояние
            current_time (ti.f32): Текущее время симуляции.
        Возвращает:
            Tuple[float, float, float]: Кортеж расстояний для (основного тела, конечностей, сенсоров)
        """
        main_body_dist = MAX_DISTANCE
        appendage_dist = MAX_DISTANCE
        sensor_dist = MAX_DISTANCE

        for i in ti.static(range(self.num_parts)):
            segment_direction = tm.vec2(0.0, 0.0)
            if i < self.num_parts - 1:
                segment_direction = tm.normalize(self.pivot_points[i + 1] - self.pivot_points[i])
            elif i > 0:
                segment_direction = tm.normalize(self.pivot_points[i] - self.pivot_points[i - 1])
            else:
                segment_direction = self.initial_heading

            angle_rad = tm.atan2(segment_direction.y, segment_direction.x)
            rotated_point = create_rotation_matrix_2d(-angle_rad) @ (point_coords - self.pivot_points[i])
            elliptic_dims = tm.vec2(self.part_radii_list[i] * 2.5, self.part_radii_list[i] * 0.5)
            main_body_dist = blend_sdfs_smoothly(main_body_dist, calculate_ellipse_sdf(rotated_point, elliptic_dims),
                                                 self.form_smoothness)

        for limb_id in ti.static(range(self.limb_anchor_indices.shape[0])):
            pivot_id = self.limb_anchor_indices[limb_id]
            limb_length = self.limb_segment_lengths[limb_id]
            base_point = self.pivot_points[pivot_id]

            oscillation_val = 0.0
            if limb_id != 0:  # Antennas don't oscillate
                oscillation_val = 0.25 * tm.exp(-0.015 * current_time) * tm.sin(current_time * 1.5 + pivot_id * 0.5)

            for side_multiplier in ti.static((1, -1)):
                # First limb segment
                segment_end1 = base_point + side_multiplier * self.normal_vectors[pivot_id] * self.part_radii_list[
                    pivot_id] * limb_length
                segment_vec1 = create_rotation_matrix_2d(
                    -side_multiplier * (self.limb_base_angles[limb_id] + oscillation_val)) @ (segment_end1 - base_point)
                segment_end1 = base_point + segment_vec1
                current_dist = calculate_segment_sdf(point_coords, base_point, segment_end1) - 0.02
                appendage_dist = ti.min(appendage_dist, current_dist)

                segment_end2 = segment_end1 + side_multiplier * self.normal_vectors[pivot_id] * self.part_radii_list[
                    pivot_id] * limb_length * 0.7
                segment_vec2 = create_rotation_matrix_2d(
                    -side_multiplier * (
                                self.limb_base_angles[limb_id] + oscillation_val + self.hinge_flex_angles[limb_id])) @ (
                                           segment_end2 - segment_end1)
                segment_end2 = segment_end1 + segment_vec2
                current_dist = calculate_segment_sdf(point_coords, segment_end1, segment_end2) - 0.02
                appendage_dist = ti.min(appendage_dist, current_dist)

        sensor_radius = 0.015
        head_normal_vec = self.normal_vectors[0]
        head_orientation_angle = ti.atan2(head_normal_vec.y, head_normal_vec.x)
        rot_matrix = create_rotation_matrix_2d(head_orientation_angle)
        left_sensor = self.pivot_points[0] + rot_matrix @ tm.vec2(-self.vision_sensor_pos.x, self.vision_sensor_pos.y)
        right_sensor = self.pivot_points[0] + rot_matrix @ tm.vec2(self.vision_sensor_pos.x, self.vision_sensor_pos.y)

        left_sensor_dist = calculate_ellipse_sdf(point_coords - left_sensor, tm.vec2(sensor_radius, sensor_radius))
        right_sensor_dist = calculate_ellipse_sdf(point_coords - right_sensor, tm.vec2(sensor_radius, sensor_radius))
        sensor_dist = ti.min(left_sensor_dist, right_sensor_dist)

        return main_body_dist, appendage_dist, sensor_dist


class CreatureDisplay(SDFRenderer):
    """
    Класс для отображения анимированного существа, наследующий функциональность SDFRenderer.
    Управляет рендерингом различных частей существа (тела, конечностей, глаз) с разными цветами
    и эффектами.
    """

    def __init__(self, organism_model: DynamicOrganism,
                 smooth_factor: ti.f32 = 0.005,
                 display_scale: ti.f32 = 1.0,
                 body_hue: tm.vec3 = deep_shade,
                 eye_hue: tm.vec3 = pure_light,
                 limb_hue: tm.vec3 = deep_shade,
                 highlight_hue: tm.vec3 = bright_accent,
                 canvas_name: str = "Animated Organism",
                 dimensions: Optional[Tuple[int, int]] = None,
                 color_gamma: float = 2.2):

        super().__init__(organism_model, smooth_factor=smooth_factor, display_scale=display_scale,
                         object_hue=body_hue, canvas_name=canvas_name,
                         dimensions=dimensions, color_gamma=color_gamma)
        self.organism_model = organism_model
        self.eye_hue = eye_hue
        self.limb_hue = limb_hue
        self.highlight_hue = highlight_hue

    @ti.kernel
    def setup_scene(self):
        """
        Инициализирует начальные позиции организма.
        """
        self.organism_model.initialize_positions()

    @ti.kernel
    def update_simulation(self, current_time: ti.f32, pointer_coords: tm.vec2):
        """
        Обновляет динамику организма, направляя его к позиции указателя мыши

        Аргументы:
            current_time (ti.f32): Текущее время симуляции
            pointer_coords (tm.vec2): Координаты указателя мыши
        """
        self.organism_model.guide_to_target(pointer_coords, 0.15)

    @ti.func
    def get_pixel_color(self, normalized_coords: tm.vec2, current_time: ti.f32, pointer_coords: tm.vec2):
        """
        Вычисляет итоговый цвет пикселя, комбинируя фон и различные части организма (тело, конечности, глаза)

        Аргументы:
            normalized_coords (tm.vec2): Нормализованные координаты пикселя
            current_time (ti.f32): Текущее время симуляции
            pointer_coords (tm.vec2): Координаты указателя мыши

        Возвращает:
            tm.vec3: Итоговый цветовое значение RGB
        """
        normalized_coords *= self.display_scale
        main_body_dist, limb_dist, ocular_dist = self.organism_model.query_distance(normalized_coords, current_time)

        gradient_factor = (normalized_coords.y + 0.5) / 1.0
        gradient_factor = tm.clamp(gradient_factor, 0.0, 1.0)
        final_hue = tm.mix(dawn_yellow, sunset_red, gradient_factor)


        limb_alpha = tm.smoothstep(self.smooth_factor, 0.0, limb_dist)
        final_hue = tm.mix(final_hue, self.limb_hue, limb_alpha)

        main_body_alpha = tm.smoothstep(self.smooth_factor, 0.0, main_body_dist)
        final_hue = tm.mix(final_hue, self.object_hue, main_body_alpha)

        head_center = self.organism_model.pivot_points[0]
        distance_to_head = (normalized_coords - head_center).norm()
        head_normal_vec = self.organism_model.normal_vectors[
            0] if self.organism_model.num_parts > 1 else self.organism_model.initial_heading
        head_orientation_angle = tm.atan2(head_normal_vec.y, head_normal_vec.x)
        rotated_uv_for_head = create_rotation_matrix_2d(-head_orientation_angle) @ (normalized_coords - head_center)

        if distance_to_head < 0.08:
            stripe_pattern = tm.sin(rotated_uv_for_head.y * 80.0 + current_time * 2.0) > 0.5
            if stripe_pattern and main_body_alpha > 0.5:
                final_hue = tm.mix(final_hue, self.highlight_hue, 0.8)

        eye_alpha = tm.smoothstep(self.smooth_factor, 0.0, ocular_dist)
        final_hue = tm.mix(final_hue, self.eye_hue, eye_alpha)

        return final_hue


if __name__ == "__main__":
    ti.init(arch=ti.opengl)
    animated_creature = DynamicOrganism(
        form_smoothness=0.1,
        limb_anchor_indices=LIMB_ANCHOR_INDICES,
        limb_segment_lengths=LIMB_EXTENT_VALS,
        limb_base_angles=LIMB_BASE_ANGLES,
        hinge_flex_angles=JOINT_BEND_ANGLES
    )
    creature_renderer = CreatureDisplay(
        animated_creature,
        display_scale=2,
        body_hue=deep_shade,
        highlight_hue=bright_accent,
        canvas_name="Creature"
    )
    creature_renderer.start_rendering_loop()