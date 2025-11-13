from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
@dataclass(frozen=True)
class Item:
    value: float
    weight: float
    category: int


@dataclass
class GAConfig:  #налаштування генетичного алгоритму
    capacity: float  #місткість рюкзака
    population_size: int = 80  #популяція
    generations: int = 250  #кількість поколінь
    crossover_rate: float = 0.9  #імовірність кросоверу
    mutation_rate: float = 0.02
    tournament_k: int = 3
    elitism: int = 2
    random_seed: int = 42
    penalty_overweight: float = 1_000.0
    penalty_category: float = 1_000.0
    penalty_incompat: float = 1_000.0
    stagnation_patience: int = 40


def random_solution(n_items: int) -> np.ndarray:  #генерація вектора рішення
    #імовірність «1» ~ 0.5, тип int8 економить пам’ять
    return (np.random.rand(n_items) < 0.5).astype(np.int8)


def weight_of(sol: np.ndarray, items: List[Item]) -> float:  #обчислення ваги бітового рішення
    #сумуємо ваги тільки для обраних предметів
    w = sum(it.weight for i, it in enumerate(items) if sol[i])
    return float(w)  #Повертаємо як float для однорідності


def value_of(sol: np.ndarray, items: List[Item]) -> float:  #сумарна цінність бітового рішення
    #а тут цінності тільки для обраних предметів
    v = sum(it.value for i, it in enumerate(items) if sol[i])
    return float(v)  #Повертаємо як float


def repair(  #система щоб якось відновити краще рішення
    sol: np.ndarray,  #вектор рішення
    items: List[Item],  #список айтемів
    cfg: GAConfig,  #конфігурація алгоритму сюди
    incompat_pairs: Iterable[Tuple[int, int]],  #пари індексів які нельзя брати
) -> np.ndarray:
    fixed = sol.copy()  #працюємо з копію щоб не використовувати оригінал

    by_cat: Dict[int, List[int]] = {}  #індекси обраних айтемів за категоріями
    for i, it in enumerate(items):  #перебираємо всі
        if fixed[i]:  #якщо обраний то біт=1
            by_cat.setdefault(it.category, []).append(i)  #додаємо індекс у список його категорії

    #перевіряємо чи не вибрали більше одного предмету для кожної категорії
    for _, idxs in by_cat.items():
        if len(idxs) <= 1:  #якщо нуль або один то нормально
            continue
        #сортуємо спадаючи за цінністю
        idxs_sorted = sorted(idxs, key=lambda k: items[k].value, reverse=True)
        #лишаємо лише найцінніше, інше відключаємо
        for j in idxs_sorted[1:]:
            fixed[j] = 0  #скидаємо їх

    #перевіряємо несумісні пари
    for i, j in incompat_pairs:
        if fixed[i] and fixed[j]:  #якщо обидва з пари активні
            if items[i].value >= items[j].value:  #залишаємо предмет з більшою цінністю
                fixed[j] = 0  #менш цінний вимикаємо
            else:
                fixed[i] = 0  #або вимикаємо інший

    total_w = weight_of(fixed, items)  #загальна вага після попередніх кроків
    if total_w > cfg.capacity:  #дивимось чи влізає
        chosen = [idx for idx in range(len(items)) if fixed[idx]]  #список вибраних
        #сортуємо за ціна/вага (щільність цінності)
        chosen_sorted = sorted(
            chosen, key=lambda k: items[k].value / max(items[k].weight, 1e-9)
        )
        #викидаємо найгірші, поки вага не в межах
        for idx in chosen_sorted:
            fixed[idx] = 0
            total_w -= items[idx].weight
            if total_w <= cfg.capacity:
                break

    return fixed  #вертаємо пофікшене рішення


def fitness(  #вища оцінка = краще
    sol: np.ndarray,  #кандидатне рішення (бітовий вектор)
    items: List[Item],  #опис предметів
    cfg: GAConfig,  #налаштування штрафів і місткість
    incompat_pairs: Iterable[Tuple[int, int]],  #список несумісностей
) -> float:
    total_value = value_of(sol, items)  #обчислюємо цінність обраних предметів
    total_weight = weight_of(sol, items)  #обчислюємо вагу обраних предметів

    penalty = 0.0  #штраф

    #перевіряємо перевищення ваги
    if total_weight > cfg.capacity:
        #штраф пропорційний зайвій вазі
        penalty += cfg.penalty_overweight * (total_weight - cfg.capacity)

    cat_counts: Dict[int, int] = {}  #скільки обраних предметів у кожній категорії
    for i, it in enumerate(items):
        if sol[i]:  #якщо щось обрали
            cat_counts[it.category] = cat_counts.get(it.category, 0) + 1

    #скільки лишніх предметів понад 1 на категорію
    cat_viol = sum(max(0, c - 1) for c in cat_counts.values())
    penalty += cfg.penalty_category * cat_viol  #штраф за порушення категорій

    incompat_viol = 0  #кількість активних несумісних пар
    for i, j in incompat_pairs:
        if sol[i] and sol[j]:  #якщо обидва з пари обрані
            incompat_viol += 1
    penalty += cfg.penalty_incompat * incompat_viol  #штраф за несумісність

    return total_value - penalty  #повертаємо цінність мінус штрафи


#тут оператори ГА починаються


def tournament_select(pop: List[np.ndarray], fits: np.ndarray, k: int) -> np.ndarray:
    """Турнірний відбір."""
    idxs = np.random.choice(len(pop), size=k, replace=False)  #k індексів без повторів
    best = idxs[np.argmax(fits[idxs])]  #знаходимо індекс найкращого серед обраних
    return pop[best].copy()  #повертаємо копію


def one_point_crossover(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Одноточковий кросовер."""
    if len(a) < 2:  #якщо хромосома надто коротка для розрізу
        return a.copy(), b.copy()
    point = np.random.randint(1, len(a))  #точка розрізу між 1 і n-1
    c1 = np.concatenate([a[:point], b[point:]])  #голова A + хвіст B
    c2 = np.concatenate([b[:point], a[point:]])  #голова B + хвіст A
    return c1, c2


def mutate(bits: np.ndarray, rate: float) -> None:
    """Побітова мутація in-place."""
    mask = np.random.rand(bits.size) < rate  #для кожного біта вирішуємо, чи мутує він
    bits[mask] ^= 1  #інвертуємо вибрані біти


#еволюція тут


def evolve(  #повертає найкращу знайдену особу і фітнес
    items: List[Item],  #каталог
    incompat_pairs: List[Tuple[int, int]],
    cfg: GAConfig,  #налаштування ГА
) -> Tuple[np.ndarray, float]:
    np.random.seed(cfg.random_seed)  #фікс зерна
    random.seed(cfg.random_seed)

    n = len(items)  #довжина хромосоми = кількість предметів
    #ремонтуємо стартову популяцію
    pop = [
        repair(random_solution(n), items, cfg, incompat_pairs)
        for _ in range(cfg.population_size)
    ]

    best_sol: np.ndarray | None = None  #поки нема кращого рішення
    best_fit: float = -np.inf  #фітнес найкращого = мінус безкінечність
    stagnant = 0  #скільки поколінь без покращення

    for _ in range(cfg.generations):
        fits = np.array([fitness(ind, items, cfg, incompat_pairs) for ind in pop])
        elite_idx = fits.argsort()[::-1][: cfg.elitism]  #індекси найкращих
        elites = [pop[i].copy() for i in elite_idx]  #копії еліти

        #оновлюємо глобально найкраще рішення
        if fits[elite_idx[0]] > best_fit:
            best_fit = float(fits[elite_idx[0]])
            best_sol = pop[elite_idx[0]].copy()
            stagnant = 0
        else:
            stagnant += 1
            if stagnant >= cfg.stagnation_patience:
                break  #дострокова зупинка

        new_pop: List[np.ndarray] = elites  #починаємо нове покоління з еліти

        while len(new_pop) < cfg.population_size:
            p1 = tournament_select(pop, fits, cfg.tournament_k)
            p2 = tournament_select(pop, fits, cfg.tournament_k)

            if np.random.rand() < cfg.crossover_rate:
                c1, c2 = one_point_crossover(p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()

            mutate(c1, cfg.mutation_rate)
            mutate(c2, cfg.mutation_rate)

            c1 = repair(c1, items, cfg, incompat_pairs)
            c2 = repair(c2, items, cfg, incompat_pairs)

            new_pop.extend([c1, c2])

        pop = new_pop[: cfg.population_size]  #обрізаємо до потрібного розміру

    assert best_sol is not None  #найкраще рішення має бути визначене
    return best_sol, best_fit


#--- завантаження задачі з JSON-файлу ---


def load_problem_from_json(path: str) -> Tuple[List[Item], List[Tuple[int, int]], GAConfig]:
    """приклад щоб був:

    {
      "capacity": 18,
      "items": [
        { "value": 18, "weight": 4, "category": 0 },
        ...
      ],
      "incompat_pairs": [
        [0, 3], [4, 10]
      ],
      "ga_config": {
        "population_size": 80,
        "generations": 300,
        "crossover_rate": 0.9,
        "mutation_rate": 0.02,
        "elitism": 2,
        "tournament_k": 3,
        "stagnation_patience": 50,
        "random_seed": 7
      }
    }
    """
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    #предмети
    items_data = data["items"]
    items = [
        Item(
            value=float(d["value"]),
            weight=float(d["weight"]),
            category=int(d["category"]),
        )
        for d in items_data
    ]

    #несумісні
    incompat_pairs = [
        (int(i), int(j)) for i, j in data.get("incompat_pairs", [])
    ]

    ga_data = data.get("ga_config", {})

    #створюємо GAConfig і залишаємо за умовчанням тут penalty
    cfg = GAConfig(
        capacity=float(data["capacity"]),
        population_size=int(ga_data.get("population_size", 80)),
        generations=int(ga_data.get("generations", 250)),
        crossover_rate=float(ga_data.get("crossover_rate", 0.9)),
        mutation_rate=float(ga_data.get("mutation_rate", 0.02)),
        tournament_k=int(ga_data.get("tournament_k", 3)),
        elitism=int(ga_data.get("elitism", 2)),
        random_seed=int(ga_data.get("random_seed", 42)),
        stagnation_patience=int(ga_data.get("stagnation_patience", 40)),
    )

    return items, incompat_pairs, cfg


if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.json"

    items, incompat_pairs, cfg = load_problem_from_json(config_file)

    best, best_fit = evolve(items, incompat_pairs, cfg)
    total_w = weight_of(best, items)
    total_v = value_of(best, items)

    chosen = [i for i, bit in enumerate(best) if bit]

    print("config file:", config_file)
    print("chosen item indices:", chosen)
    print("total value:", total_v)
    print("total weight:", total_w)
    print("fitness:", best_fit)
