from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SEED = 42

ENTITY_TYPES = [
    "ИМЯ",
    "ДАТА",
    "ТЕЛЕФОН",
    "ПОЧТА",
    "ИДЕНТИФИКАТОР",
    "МЕСТО",
    "ОРГАНИЗАЦИЯ",
    "ВОЗРАСТ",
]

BIO_LABELS = ["O"] + [f"{prefix}-{etype}" for etype in ENTITY_TYPES for prefix in ("B", "I")]

TOKEN_RE = re.compile(r"[А-Яа-яЁёA-Za-z0-9]+|[^\s]")


def tokenize_with_offsets(text: str) -> tuple[list[str], list[list[int]]]:
    tokens: list[str] = []
    offsets: list[list[int]] = []
    for m in TOKEN_RE.finditer(text):
        tokens.append(m.group(0))
        offsets.append([m.start(), m.end()])
    return tokens, offsets


def entities_to_bio(
    text: str,
    entities: list[dict],
    tokens: list[str],
    offsets: list[list[int]],
) -> list[str]:
    bio = ["O"] * len(tokens)
    sorted_ents = sorted(entities, key=lambda e: (e["start"], e["end"]))
    for idx, ent in enumerate(sorted_ents):
        s, e, t, txt = ent["start"], ent["end"], ent["type"], ent["text"]
        assert 0 <= s < e <= len(text), f"Out of bounds: {ent} in len={len(text)}"
        assert text[s:e] == txt, f"Substring mismatch: {text[s:e]!r} != {txt!r}"
        if idx > 0:
            prev = sorted_ents[idx - 1]
            assert prev["end"] <= s, f"Overlap detected: {prev} vs {ent}"
        matched = [i for i, (ts, te) in enumerate(offsets) if ts >= s and te <= e]
        assert matched, f"No tokens matched for {ent}"
        assert offsets[matched[0]][0] == s and offsets[matched[-1]][1] == e, (
            f"Token alignment mismatch for {ent}: "
            f"{offsets[matched[0]]}..{offsets[matched[-1]]} vs ({s}, {e})"
        )
        bio[matched[0]] = f"B-{t}"
        for j in matched[1:]:
            bio[j] = f"I-{t}"
    return bio


def build_from_parts(parts: list[str | tuple[str, str]]) -> tuple[str, list[dict]]:
    chunks: list[str] = []
    entities: list[dict] = []
    pos = 0
    for part in parts:
        if isinstance(part, tuple):
            etype, etext = part
            entities.append({"start": pos, "end": pos + len(etext), "type": etype, "text": etext})
            chunks.append(etext)
            pos += len(etext)
        else:
            chunks.append(part)
            pos += len(part)
    return "".join(chunks), entities


def age_str(n: int) -> str:
    if 11 <= n % 100 <= 14:
        word = "лет"
    elif n % 10 == 1:
        word = "год"
    elif 2 <= n % 10 <= 4:
        word = "года"
    else:
        word = "лет"
    return f"{n} {word}"


# Полностью синтетические и непересекающиеся по сплитам пулы значений
POOLS = {
    "train": {
        "male_nom": [
            "Иванов Иван", "Петров Андрей Сергеевич", "Смирнов Алексей", "Соколов Дмитрий Павлович",
            "Волков Николай Игоревич", "Лебедев О. В.", "Козлов Сергей", "Новиков П.А.",
            "Морозов Виктор", "Орлов А. И.", "Фёдоров Илья", "Зайцев Максим",
        ],
        "male_gen": [
            "Иванова Ивана", "Петрова Андрея", "Смирнова Алексея Сергеевича", "Соколова Дмитрия",
            "Волкова Н. И.", "Лебедева Олега", "Козлова Сергея", "Новикова П. А.",
        ],
        "male_dat": [
            "Иванову Ивану", "Петрову Андрею", "Смирнову А. С.", "Соколову Дмитрию",
            "Орлову Виктору", "Фёдорову Илье", "Зайцеву М. В.",
        ],
        "fem_nom": [
            "Иванова Мария", "Петрова Анна Сергеевна", "Смирнова Ольга", "Соколова Е. В.",
            "Волкова Татьяна", "Лебедева Надежда", "Козлова-Орлова Ирина", "Новикова Юлия",
            "Морозова К.А.", "Зайцева Елена",
        ],
        "fem_gen": [
            "Ивановой Марии", "Петровой Анны", "Смирновой Ольги", "Соколовой Е. В.",
            "Волковой Татьяны", "Козловой-Орловой Ирины", "Морозовой Ксении",
        ],
        "cities": [
            "г. Петрозаводск", "г. Кондопога", "г. Сегежа", "г. Сортавала",
            "г. Костомукша", "г. Олонец", "г. Медвежьегорск", "г. Пудож",
        ],
        "cities_loc": [
            "г. Петрозаводске", "г. Кондопоге", "г. Сегеже", "г. Сортавале",
            "г. Костомукше", "г. Олонце",
        ],
        "streets": [
            "ул. Учебная, д. 1", "пр. Тестовый, д. 12", "ул. Синтетическая, д. 5",
            "пер. Примерный, д. 3", "ул. Демо-Северная, д. 8",
        ],
        "orgs": [
            "ГБУЗ «Учебная больница №1»", "ГБУЗ «Учебная поликлиника №2»",
            "ООО «СинтезМед-Тест»", "Клиника «Пример-Здоровье»",
            "ФГБУЗ «Тестовый медцентр №3»", "БУЗ «Демо-стационар»",
        ],
        "domains": ["example.org", "example.test", "med.invalid", "demo.example"],
    },
    "val": {
        "male_nom": [
            "Белов Артём", "Громов Степан Олегович", "Тарасов Г. Л.",
            "Крылов-Титов Денис", "Павлов Роман", "Семенов Е. В.",
        ],
        "male_gen": [
            "Белова Артёма", "Громова Степана", "Тарасова Г. Л.", "Крылова-Титова Дениса",
        ],
        "male_dat": ["Белову Артёму", "Громову Степану", "Павлову Роману", "Семенову Е. В."],
        "fem_nom": [
            "Белова Дарья", "Громова Светлана", "Тарасова Н. С.",
            "Крылова-Титова Вера", "Павлова Марина",
        ],
        "fem_gen": ["Беловой Дарьи", "Громовой Светланы", "Тарасовой Н. С.", "Павловой Марины"],
        "cities": [
            "г. Мурманск", "г. Апатиты", "г. Мончегорск", "г. Архангельск", "г. Северодвинск",
        ],
        "cities_loc": [
            "г. Мурманске", "г. Апатитах", "г. Архангельске", "г. Северодвинске",
        ],
        "streets": ["ул. Лабораторная, д. 4", "пр. Учебный, д. 9", "ул. Академическая, д. 2"],
        "orgs": [
            "ГБУЗ «Северный учебный диспансер»", "ООО «АналитикМед-Демо»",
            "Городская учебная клиника №5", "ФГБУ «Пример-Кардио»",
        ],
        "domains": ["sample.example", "clinic.invalid", "testmail.example"],
    },
    "test": {
        "male_nom": [
            "Кузнецов Борис", "Степанов Лев Николаевич", "Тихонов Р.П.",
            "Марков-Васильев Кирилл", "Егоров Фёдор", "Захаров А. Ю.",
        ],
        "male_gen": [
            "Кузнецова Бориса", "Степанова Льва", "Тихонова Р. П.", "Маркова-Васильева Кирилла",
        ],
        "male_dat": ["Кузнецову Борису", "Степанову Льву", "Егорову Фёдору", "Захарову А. Ю."],
        "fem_nom": [
            "Кузнецова Инна", "Степанова Алина", "Тихонова Л.В.",
            "Маркова-Васильева Полина", "Егорова София",
        ],
        "fem_gen": ["Кузнецовой Инны", "Степановой Алины", "Тихоновой Л. В.", "Егоровой Софии"],
        "cities": [
            "г. Санкт-Петербург", "г. Ростов-на-Дону", "г. Йошкар-Ола",
            "г. Выборг", "г. Великий Новгород",
        ],
        "cities_loc": [
            "г. Санкт-Петербурге", "г. Ростове-на-Дону", "г. Йошкар-Оле", "г. Выборге",
        ],
        "streets": ["ул. Испытательная, д. 7", "наб. Макетная, д. 11", "ул. Пробная, д. 6"],
        "orgs": [
            "ГБУЗ «Макетная больница №9»", "ООО «МедКонтур-Учебный»",
            "ФГБУЗ «Демо-центр терапии №4»", "Поликлиника «Образец-Мед»",
        ],
        "domains": ["sandbox.invalid", "edu-test.example", "demo-hosp.example"],
    },
}

POOLS["train"]["fem_dat"] = [
    "Ивановой Марии", "Петровой Анне", "Смирновой Ольге", "Соколовой Е. В.",
    "Волковой Татьяне", "Козловой-Орловой Ирине", "Морозовой Ксении",
]
POOLS["val"]["fem_dat"] = [
    "Беловой Дарье", "Громовой Светлане", "Тарасовой Н. С.", "Павловой Марине",
]
POOLS["test"]["fem_dat"] = [
    "Кузнецовой Инне", "Степановой Алине", "Тихоновой Л. В.", "Егоровой Софии",
]

MONTHS_GEN = [
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]


def make_date(rng: random.Random) -> str:
    d = rng.randint(1, 28)
    m = rng.randint(1, 12)
    y = rng.randint(2023, 2026)
    fmt = rng.choice(["dot", "iso", "rus", "slash"])
    if fmt == "dot":
        return f"{d:02d}.{m:02d}.{y}"
    if fmt == "iso":
        return f"{y}-{m:02d}-{d:02d}"
    if fmt == "slash":
        return f"{d:02d}/{m:02d}/{y}"
    return f"{d} {MONTHS_GEN[m - 1]} {y} г."


def make_phone(rng: random.Random, idx: int, allow_wrap: bool = True) -> tuple[str, list[str]]:
    a = idx % 100
    b = (idx * 7 + 13) % 100
    choices = ["plus_space", "eight_paren", "eight_dash", "compact"]
    if allow_wrap:
        choices.append("wrapped")
    fmt = rng.choice(choices)
    if fmt == "plus_space":
        return f"+7 900 000-{a:02d}-{b:02d}", []
    if fmt == "eight_paren":
        return f"8 (900) 000-{a:02d}-{b:02d}", []
    if fmt == "eight_dash":
        return f"8-900-000-{a:02d}-{b:02d}", []
    if fmt == "compact":
        return f"+7900000{a:02d}{b:02d}", []
    return f"+7 900\n000-{a:02d}-{b:02d}", ["wrap"]


def make_email(rng: random.Random, split: str, idx: int) -> str:
    prefix = rng.choice(["patient", "test", "demo", "user", "case"])
    sep = rng.choice(["", ".", "_", "-"])
    dom = rng.choice(POOLS[split]["domains"])
    return f"{prefix}{sep}{idx:03d}@{dom}"


def make_id(rng: random.Random, idx: int, force_polis: bool = False) -> tuple[str, list[str]]:
    if force_polis or rng.random() < 0.65:
        return f"полис 0000 {idx:06d}", ["polis_std"]
    alt = rng.choice(["snils", "card", "ib"])
    if alt == "snils":
        return f"СНИЛС 000-000-000 {idx % 99:02d}", ["id_alt_snils"]
    if alt == "card":
        return f"карта №000{idx:03d}", ["id_alt_card"]
    return f"ИБ №0000-{idx:03d}", ["id_alt_ib"]


def pick_name(rng: random.Random, split: str, case: str = "nom") -> tuple[str, list[str]]:
    p = POOLS[split]
    key = rng.choice(["male_" + case, "fem_" + case])
    val = rng.choice(p[key])
    tags: list[str] = []
    if "-" in val:
        tags.append("hyphen")
    if "." in val:
        tags.append("initials")
    if case != "nom":
        tags.append("inflection")
    return val, tags


def make_place(rng: random.Random, split: str, loc: bool = False, with_street: bool = False) -> tuple[str, list[str]]:
    p = POOLS[split]
    city = rng.choice(p["cities_loc"] if loc else p["cities"])
    tags = ["hyphen"] if "-" in city else []
    if loc:
        tags.append("inflection")
    if with_street:
        return f"{city}, {rng.choice(p['streets'])}", tags
    return city, tags


def make_positive_record(fam: str, rng: random.Random, split: str, idx: int) -> tuple[str, list[dict], list[str]]:
    tags: list[str] = []
    org = rng.choice(POOLS[split]["orgs"])
    dt = make_date(rng)
    age = age_str(rng.randint(18, 92))
    ph, t_ph = make_phone(rng, idx)
    em = make_email(rng, split, idx)
    ident, t_id = make_id(rng, idx)

    if fam == "pos_t01":
        nm, t_nm = pick_name(rng, split, "nom")
        tags += t_nm
        parts = [
            "Приём терапевта ", ("ДАТА", dt), ". Пациент: ", ("ИМЯ", nm),
            " (", ("ВОЗРАСТ", age), "). Учреждение: ", ("ОРГАНИЗАЦИЯ", org),
            ". Жалобы на умеренную слабость, АД 120/80 мм рт. ст.",
        ]
    elif fam == "pos_t02":
        nm, t_nm = pick_name(rng, split, "gen")
        pl, t_pl = make_place(rng, split, loc=True)
        tags += t_nm + t_pl + t_id
        parts = [
            "Выписка для ", ("ИМЯ", nm), ", наблюдавшегося в ", ("МЕСТО", pl),
            " до ", ("ДАТА", dt), ". Документ: ", ("ИДЕНТИФИКАТОР", ident),
            ". Состояние удовлетворительное, контроль через 14 дней.",
        ]
    elif fam == "pos_t03":
        nm, t_nm = pick_name(rng, split, "nom")
        pl, t_pl = make_place(rng, split, with_street=rng.random() < 0.5)
        tags += t_nm + t_pl + t_ph
        parts = [
            "Контактная карточка: ", ("ИМЯ", nm), "; адрес: ", ("МЕСТО", pl),
            "; тел. ", ("ТЕЛЕФОН", ph), "; эл. почта: ", ("ПОЧТА", em), ".",
        ]
    elif fam == "pos_t04":
        nm, t_nm = pick_name(rng, split, "dat")
        tags += t_nm + t_id
        parts = [
            "Направление от ", ("ДАТА", dt), " в ", ("ОРГАНИЗАЦИЯ", org),
            " выдано ", ("ИМЯ", nm), " (", ("ИДЕНТИФИКАТОР", ident),
            "). Показан общий анализ крови (СОЭ 12 мм/ч).",
        ]
    elif fam == "pos_t05":
        nm, t_nm = pick_name(rng, split, "nom")
        pl, t_pl = make_place(rng, split)
        tags += t_nm + t_pl + t_ph + ["ambig_num"]
        parts = [
            "Телефонный опрос. Абонент ", ("ТЕЛЕФОН", ph), ", ", ("ИМЯ", nm),
            ", возраст ", ("ВОЗРАСТ", age), ", проживает: ", ("МЕСТО", pl),
            ". Температура 36.6, пульс 72 уд/мин.",
        ]
    elif fam == "pos_t06":
        tags += t_ph
        parts = [
            "Запрос по электронной почте ", ("ПОЧТА", em), " поступил ", ("ДАТА", dt),
            " в ", ("ОРГАНИЗАЦИЯ", org), ". Обратный звонок: ", ("ТЕЛЕФОН", ph),
            ". Срок ответа — до 3 рабочих дней.",
        ]
    elif fam == "pos_t07":
        pl, t_pl = make_place(rng, split, loc=True)
        tags += t_pl + t_id + ["ambig_num"]
        parts = [
            "Диспансеризация ", ("ДАТА", dt), " в ", ("МЕСТО", pl),
            ": обследован пациент ", ("ВОЗРАСТ", age), ", ", ("ИДЕНТИФИКАТОР", ident),
            ". Глюкоза крови 5.1 ммоль/л, ИМТ 24.3.",
        ]
    elif fam == "pos_t08":
        pl, t_pl = make_place(rng, split)
        tags += t_pl + t_ph
        parts = [
            "Протокол осмотра: ", ("ОРГАНИЗАЦИЯ", org), " (", ("МЕСТО", pl),
            "). Больной ", ("ВОЗРАСТ", age), ", связь через ", ("ТЕЛЕФОН", ph),
            ". Назначен курс витамина D 2000 МЕ на 30 дней.",
        ]
    elif fam == "pos_t09":
        nm, t_nm = pick_name(rng, split, "nom")
        tags += t_nm + t_ph + t_id
        parts = [
            "Запись на приём: ", ("ИМЯ", nm), ", ", ("ИДЕНТИФИКАТОР", ident),
            ", дата ", ("ДАТА", dt), ". Контакты: ", ("ТЕЛЕФОН", ph),
            " / ", ("ПОЧТА", em), ".",
        ]
    elif fam == "pos_t10":
        nm, t_nm = pick_name(rng, split, "gen")
        pl, t_pl = make_place(rng, split, with_street=True)
        tags += t_nm + t_pl + ["wrap"]
        parts = [
            "Эпикриз пациента:\n", ("ИМЯ", nm), ", ", ("ВОЗРАСТ", age),
            "\nМесто регистрации: ", ("МЕСТО", pl),
            "\nОтделение: ", ("ОРГАНИЗАЦИЯ", org),
            "\nКанал уведомлений: ", ("ПОЧТА", em), "\nДинамика положительная.",
        ]
    elif fam == "pos_t11":
        nm, t_nm = pick_name(rng, split, "nom")
        tags += t_nm + t_ph + t_id
        parts = [
            "Информированное согласие подписал(а) ", ("ИМЯ", nm),
            " [", ("ИДЕНТИФИКАТОР", ident), "] ", ("ДАТА", dt),
            ". Оператор: ", ("ОРГАНИЗАЦИЯ", org),
            ". Для уточнения: ", ("ТЕЛЕФОН", ph), ".",
        ]
    elif fam == "pos_t12":
        nm, t_nm = pick_name(rng, split, "dat")
        pl, t_pl = make_place(rng, split, loc=True)
        tags += t_nm + t_pl + ["ambig_num"]
        parts = [
            "Перевод из ", ("МЕСТО", pl), " в ", ("ОРГАНИЗАЦИЯ", org),
            " выполнен ", ("ДАТА", dt), ". Пациенту ", ("ИМЯ", nm),
            " (", ("ВОЗРАСТ", age), ") проведена инфузия 250 мл физраствора, палата 12.",
        ]
    elif fam == "pos_t13":
        pl, t_pl = make_place(rng, split, with_street=rng.random() < 0.5)
        tags += t_pl + t_ph + t_id
        parts = [
            "Обращение зарегистрировано с адреса ", ("ПОЧТА", em),
            ". Идентификация: ", ("ИДЕНТИФИКАТОР", ident),
            ". Перезвонить по номеру ", ("ТЕЛЕФОН", ph),
            ". Локация: ", ("МЕСТО", pl), ".",
        ]
    elif fam == "pos_t14":
        nm, t_nm = pick_name(rng, split, rng.choice(["gen", "dat"]))
        tags += t_nm + ["ambig_num"]
        parts = [
            "Заключение комиссии ", ("ОРГАНИЗАЦИЯ", org), " от ", ("ДАТА", dt),
            " по делу ", ("ИМЯ", nm), " (", ("ВОЗРАСТ", age),
            "). Копия направлена на ", ("ПОЧТА", em),
            ". Стаж наблюдения — 6 лет, доза 10 мг/сут.",
        ]
    elif fam == "pos_t15":
        pl, t_pl = make_place(rng, split, loc=True)
        tags += t_pl + t_ph + t_id + ["ambig_num"]
        parts = [
            "Вызов бригады в ", ("МЕСТО", pl), ", дата ", ("ДАТА", dt),
            ". Пострадавший, ", ("ВОЗРАСТ", age), ", предъявил ", ("ИДЕНТИФИКАТОР", ident),
            ". Родственник на связи: ", ("ТЕЛЕФОН", ph), ". Сатурация 98%, ЧСС 84.",
        ]
    else:
        raise ValueError(f"Unknown family: {fam}")

    text, entities = build_from_parts(parts)
    return text, entities, sorted(set(tags))


NEGATIVE_TEMPLATES = {
    "neg_t01": [
        "Артериальное давление в покое 120/80 мм рт. ст., пульс ритмичный 68 уд/мин, жалоб нет.",
        "Температура тела 36.6 °C, дыхание везикулярное, хрипы не выслушиваются.",
        "Сатурация кислорода 98%, частота дыхательных движений 16 в минуту, кожные покровы чистые.",
        "Живот мягкий, безболезненный, печень не увеличена, отёков нижних конечностей нет.",
        "Масса тела 72 кг, рост 176 см, индекс массы тела составляет 23.2 кг/м².",
        "Тоны сердца ясные, ритмичные, шумы при аускультации не определяются.",
    ],
    "neg_t02": [
        "Общий анализ крови: гемоглобин 138 г/л, лейкоциты 6.1, тромбоциты 245, СОЭ 8 мм/ч.",
        "Биохимия крови: глюкоза 4.9 ммоль/л, холестерин 4.7, креатинин 82 мкмоль/л.",
        "Анализ мочи без отклонений: белок отрицателен, лейкоциты единичные в поле зрения.",
        "Уровень ТТГ в пределах референсных значений: 1.8 мМЕ/л, свободный Т4 14.2 пмоль/л.",
        "Показатель HbA1c составил 5.3%, ферритин 64 мкг/л, витамин D 34 нг/мл.",
        "ПЦР-тест на респираторные вирусы дал отрицательный результат.",
    ],
    "neg_t03": [
        "Рекомендован курс лечебной физкультуры продолжительностью 14 дней по 20 минут ежедневно.",
        "Назначена диета с ограничением соли до 5 г в сутки и контроль жидкости до 1.8 литра.",
        "Повторная оценка переносимости препарата планируется через 2 недели после начала терапии.",
        "Приём таблеток по 1 шт. два раза в день после еды, не разжёвывая.",
        "Отказ от тяжёлых физических нагрузок на период 10 суток, сон не менее 8 часов.",
        "Ингаляции солевым раствором 2 раза в сутки, курс 5 дней.",
    ],
    "neg_t04": [
        "На рентгенограмме органов грудной клетки очаговые и инфильтративные тени не выявлены.",
        "По данным УЗИ щитовидной железы структура однородная, узловые образования отсутствуют.",
        "ЭКГ: синусовый ритм, ЧСС 70 в мин, электрическая ось сердца не отклонена.",
        "Спирометрия показала сохранную проходимость дыхательных путей без бронхообструкции.",
        "ЭхоКГ: фракция выброса левого желудочка 64%, клапанный аппарат без грубой патологии.",
        "КТ-картина без признаков острого воспалительного процесса.",
    ],
    "neg_t05": [
        "В кабинете 204 проведена плановая калибровка спирометра, замечаний к прибору нет.",
        "На складе остаток стерильных перчаток — 120 упаковок, шприцев 5 мл — 450 штук.",
        "Длительность симптомов до обращения составила около 3 недель, обострений не было.",
        "Палата 312 проветрена, выполнена стандартная дезинфекция поверхностей.",
        "Код МКБ-10 J06.9: острая инфекция верхних дыхательных путей неуточнённая.",
        "Статус наблюдения: стабильное состояние без отрицательной динамики.",
    ],
    "neg_t06": [
        "Рекомендуется контроль артериального давления утром и вечером с записью в дневник.",
        "Переносимость физической нагрузки удовлетворительная, одышка при ходьбе не возникает.",
        "Головокружение и шум в ушах не беспокоят, зрение без изменений.",
        "Сон поверхностный, но пробуждения редкие; тревожность оценивается как лёгкая.",
        "Аллергический анамнез спокойный, непереносимость лекарств отрицается.",
        "Питание регулярное, питьевой режим соблюдается полностью.",
    ],
    "neg_t07": [
        "При осмотре неврологом выявлена сохранность рефлексов, менингеальные знаки отрицательные.",
        "Уровень калия 4.3 ммоль/л, натрий 141 ммоль/л, хлориды 102 ммоль/л.",
        "Нагрузочный тест перенесён без ишемических изменений на ЭКГ.",
        "Рекомендована щадящая ходьба на свежем воздухе по 40 минут в день.",
        "В анамнезе оперативных вмешательств не было, переливаний крови не проводилось.",
    ],
    "neg_t08": [
        "Состояние расценено как лёгкая степень тяжести, показаний к госпитализации нет.",
        "Длительность приступа составила около 15 минут, купирован самостоятельно в покое.",
        "Эндоскопическая картина слизистой желудка без эрозий и язвенных дефектов.",
        "Лабораторный контроль липидного профиля запланирован через 3 месяца.",
        "Повязка сухая, чистая, признаков нагноения и гиперемии краёв раны нет.",
    ],
    "neg_t09": [
        "Дифференциальный диагноз включает болезнь Паркинсона и эссенциальный тремор; данных за обострение нет.",
        "В карточке указана отрицательная реакция Вассермана и отрицательная проба Манту.",
        "По шкале Глазго уровень сознания 15 баллов, очаговой неврологической симптоматики нет.",
        "Исключён синдром Шегрена: сухость слизистых отсутствует, аутоантитела не обнаружены.",
        "Признаков синдрома Дауна и других хромосомных аномалий в описании не приведено.",
    ],
    "neg_t10": [
        "Курс реабилитации длится 18 лет... уточнение: 18 дней; стадия I, группа риска 2.",
        "Контрольный замер: 135/85, пульс 76, частота 14, корпус №4, этаж 2, кабинет 115.",
        "Назначен препарат «Кардиотест-Форте» 50 мг утром, запас на 28 суток.",
        "Серийный код тонометра 890-120-45, погрешность измерения ±3 мм рт. ст.",
        "Индекс Кетле равен 25.1; длительность наблюдения составила 12 месяцев.",
    ],
}


def make_hard_test_records() -> list[dict]:
    records: list[dict] = []

    def add(gid: str, parts: list[str | tuple[str, str]], tags: list[str], is_neg: bool = False) -> None:
        text, ents = build_from_parts(parts)
        records.append({
            "group_id": gid, "split": "test", "is_negative": is_neg,
            "tags": tags, "text": text, "entities": ents,
        })

    filler1 = (
        "Жалобы при поступлении на умеренную одышку при быстрой ходьбе, периодическое ощущение "
        "тяжести в межлопаточной области, снижение переносимости привычной физической нагрузки "
        "в течение последних трёх недель. При объективном осмотре общее состояние удовлетворительное, "
        "кожные покровы нормальной окраски, влажность сохранена, периферических отёков нет. "
        "Дыхание везикулярное, проводится равномерно по всем полям, хрипов и шума трения плевры нет. "
        "Тоны сердца приглушены, ритм правильный, частота сердечных сокращений семьдесят четыре "
        "удара в минуту, артериальное давление сто тридцать на восемьдесят пять миллиметров ртутного "
        "столба. Живот мягкий, при пальпации безболезненный во всех отделах, симптомов раздражения "
        "брюшины не выявлено. Лабораторные показатели находятся в пределах возрастной нормы, "
        "электролитный состав крови стабилен, воспалительные маркеры не повышены. "
        "По данным инструментального обследования острых очаговых изменений не обнаружено, "
        "фракция выброса сохранена, клапанная недостаточность клинически незначима. "
    )
    add("hard_01_long_overflow", [
        "Выписной эпикриз от ", ("ДАТА", "11.02.2026"), ". Пациент ",
        ("ИМЯ", "Солнцев Арсений"), ", ", ("ВОЗРАСТ", "58 лет"), ". ",
        filler1,
        "Дополнительные сведения для связи после выписки: наблюдение в ",
        ("ОРГАНИЗАЦИЯ", "ГБУЗ «Учебная кардиоклиника №8»"), " (",
        ("МЕСТО", "г. Великий Новгород"), "), контактный телефон ",
        ("ТЕЛЕФОН", "+7 900 000-77-11"), ", почта ", ("ПОЧТА", "overflow.01@sandbox.invalid"),
        ", ", ("ИДЕНТИФИКАТОР", "полис 0000 000901"), ".",
    ], ["long_overflow"])

    filler2 = (
        "Анамнез заболевания без острых эпизодов: пациент длительное время придерживается "
        "регулярного режима труда и отдыха, принимает рекомендованную базисную терапию без "
        "пропусков, ведёт дневник самоконтроля давления и массы тела. В рамках планового "
        "амбулаторного визита выполнена оценка функционального состояния дыхательной и сердечно-"
        "сосудистой систем, проверена техника выполнения дыхательных упражнений, уточнены "
        "возможные триггеры утомляемости в зимний период. Аллергические реакции на пищевые "
        "продукты и лекарственные препараты ранее не отмечались, вредные привычки отрицаются. "
        "Назначена повторная консультация специалиста, коррекция питьевого режима, умеренные "
        "аэробные нагрузки три раза в неделю под контролем пульса и самочувствия. "
        "Выполнена профилактическая беседа о правилах хранения препаратов в домашних условиях, "
        "а также о необходимости своевременного обращения при появлении новых симптомов. "
    )
    add("hard_02_long_overflow_2", [
        "Амбулаторная запись (", ("ДАТА", "2026-08-19"), "). ",
        filler2,
        "Карточка прикрепления: ", ("ИМЯ", "Глебова Н. Т."), ", ",
        ("ВОЗРАСТ", "49 лет"), ", ", ("ИДЕНТИФИКАТОР", "СНИЛС 000-000-000 88"),
        ", тел. ", ("ТЕЛЕФОН", "8 (900) 000-66-22"),
        ", эл. адрес ", ("ПОЧТА", "longcase.02@edu-test.example"), ".",
    ], ["long_overflow", "initials", "id_alt_snils"])

    add("hard_03_rare_subtokens", [
        "Консультация для ", ("ИМЯ", "Швальбенштейн-Кронштадтский Викентий"),
        " (", ("ВОЗРАСТ", "63 года"), ") в учреждении ",
        ("ОРГАНИЗАЦИЯ", "ФГБУЗ «Учебно-экспериментальный центр кардиоревматологии и пульмонологии»"),
        ", ", ("МЕСТО", "г. Петропавловск-Камчатский"), ". Запись от ",
        ("ДАТА", "17 октября 2026 г."), ".",
    ], ["rare_subtoken", "hyphen"])

    add("hard_04_ambig_nums", [
        "Осмотр ", ("ДАТА", "03/05/2026"), ": возраст ", ("ВОЗРАСТ", "41 год"),
        ", стаж наблюдения 14 лет, палата 304, код I10, АД 125/80 мм рт. ст., ",
        "температура 36.7 °C, курс 7 дней, ", ("ИДЕНТИФИКАТОР", "полис 0000 000904"),
        ".",
    ], ["ambig_num", "polis_std"])

    add("hard_05_regex_conflict", [
        "Заявка на проверку прибора (серийный код 89000001234): ",
        ("ИМЯ", "Корнилова В. С."), ", ", ("ИДЕНТИФИКАТОР", "СНИЛС 000-000-000 45"),
        ", резервный ", ("ИДЕНТИФИКАТОР", "карта №000712"),
        ", тел. ", ("ТЕЛЕФОН", "8 (900)\n000-88-99"),
        ", почта ", ("ПОЧТА", "conflict_05@demo-hosp.example"), ".",
    ], ["regex_conflict", "wrap", "initials", "id_alt_snils", "id_alt_card"])

    add("hard_06_clinical_eponyms", [
        "В клиническом разборе рассмотрены болезнь Паркинсона, синдром Шегрена, "
        "проба Манту и реакция Вассермана; шкала Глазго 15 баллов, отделение терапии №2, "
        "кабинет 115, препарат «Кардиотест-Форте», длительность курса 18 месяцев.",
    ], ["clinical_eponym", "ambig_num"], is_neg=True)

    add("hard_07_initials_wraps", [
        "Пациентка ", ("ИМЯ", "К. А. Петрова-Водкина"), " направлена в ",
        ("ОРГАНИЗАЦИЯ", "ГБУЗ «Учебная\nбольница №4»"),
        " (", ("ДАТА", "2026-09-01"), "). Контакт: ", ("ПОЧТА", "test.wrap@sandbox.invalid"), ".",
    ], ["initials", "hyphen", "wrap"])

    add("hard_08_nested_quotes", [
        "Выдано пациенту ", ("ИМЯ", "Брунеллески-Завадскому Аркадию"),
        " (", ("ВОЗРАСТ", "67 лет"), ") в ",
        ("ОРГАНИЗАЦИЯ", "ФГБУЗ «Городская клиническая учебная поликлиника №7»"),
        ", ", ("МЕСТО", "г. Ростов-на-Дону"), ", ", ("ДАТА", "02 апреля 2026 г."), ".",
    ], ["rare_subtoken", "hyphen", "inflection"])

    return records


def main() -> None:
    rng = random.Random(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    schema = {
        "scheme": "BIO",
        "entity_types": ENTITY_TYPES,
        "labels": BIO_LABELS,
        "label2id": {lbl: i for i, lbl in enumerate(BIO_LABELS)},
        "id2label": {i: lbl for i, lbl in enumerate(BIO_LABELS)},
        "risk_levels": {
            "ИМЯ": "прямой идентификатор (высокий)",
            "ИДЕНТИФИКАТОР": "прямой идентификатор (критический)",
            "ТЕЛЕФОН": "контакт (критический)",
            "ПОЧТА": "контакт (критический)",
            "ДАТА": "квазиидентификатор (средний/высокий)",
            "МЕСТО": "квазиидентификатор (средний/высокий)",
            "ОРГАНИЗАЦИЯ": "организация (средний)",
            "ВОЗРАСТ": "косвенный идентификатор (средний)",
        },
        "regex_covered_classes": ["ПОЧТА", "ТЕЛЕФОН", "ИДЕНТИФИКАТОР (только формат полис 0000 000000)"],
    }
    (DATA_DIR / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")

    raw_records: list[dict] = []
    idx = 1

    split_pos = {
        "train": ([f"pos_t{i:02d}" for i in range(1, 10)], 14),
        "val":   ([f"pos_t{i:02d}" for i in range(10, 13)], 10),
        "test":  ([f"pos_t{i:02d}" for i in range(13, 16)], 10),
    }
    for sp, (fams, per_fam) in split_pos.items():
        for fam in fams:
            for _ in range(per_fam):
                text, ents, tags = make_positive_record(fam, rng, sp, idx)
                raw_records.append({
                    "group_id": fam, "split": sp, "is_negative": False,
                    "tags": tags, "text": text, "entities": ents,
                })
                idx += 1

    split_neg = {
        "train": [f"neg_t{i:02d}" for i in range(1, 7)],
        "val":   ["neg_t07", "neg_t08"],
        "test":  ["neg_t09", "neg_t10"],
    }
    for sp, fams in split_neg.items():
        for fam in fams:
            for text in NEGATIVE_TEMPLATES[fam]:
                tags = ["clinical_eponym"] if fam == "neg_t09" else (["ambig_num"] if fam == "neg_t10" else [])
                raw_records.append({
                    "group_id": fam, "split": sp, "is_negative": True,
                    "tags": tags, "text": text, "entities": [],
                })

    raw_records.extend(make_hard_test_records())

    records: list[dict] = []
    for k, rec in enumerate(raw_records, start=1):
        tokens, offsets = tokenize_with_offsets(rec["text"])
        bio_tags = entities_to_bio(rec["text"], rec["entities"], tokens, offsets)
        records.append({
            "id": f"rec_{k:04d}",
            "split": rec["split"],
            "group_id": rec["group_id"],
            "is_negative": rec["is_negative"],
            "tags": rec["tags"],
            "text": rec["text"],
            "entities": rec["entities"],
            "tokens": tokens,
            "token_offsets": offsets,
            "bio_tags": bio_tags,
        })

    groups_by_split = defaultdict(set)
    for r in records:
        groups_by_split[r["split"]].add(r["group_id"])
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert groups_by_split[a].isdisjoint(groups_by_split[b]), f"Group leak {a}/{b}!"

    split_counts = Counter(r["split"] for r in records)
    neg_counts = Counter(r["split"] for r in records if r["is_negative"])
    ent_total = Counter()
    ent_by_split = {sp: Counter() for sp in ("train", "val", "test")}
    for r in records:
        for e in r["entities"]:
            ent_total[e["type"]] += 1
            ent_by_split[r["split"]][e["type"]] += 1

    assert len(records) >= 120
    assert sum(neg_counts.values()) >= 30
    for et in ENTITY_TYPES:
        assert ent_total[et] >= 25, f"Too few entities for {et}: {ent_total[et]}"
        assert ent_by_split["train"][et] >= 10
        assert ent_by_split["val"][et] >= 5
        assert ent_by_split["test"][et] >= 5

    with (DATA_DIR / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for sp in ("train", "val", "test"):
        with (DATA_DIR / f"{sp}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                if r["split"] == sp:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "seed": SEED,
        "total_records": len(records),
        "splits": dict(split_counts),
        "negative_records_total": int(sum(neg_counts.values())),
        "negative_by_split": dict(neg_counts),
        "total_entities": int(sum(ent_total.values())),
        "entities_total_by_class": {et: int(ent_total[et]) for et in ENTITY_TYPES},
        "entities_by_split": {
            sp: {et: int(ent_by_split[sp][et]) for et in ENTITY_TYPES}
            for sp in ("train", "val", "test")
        },
        "groups_by_split": {sp: sorted(groups_by_split[sp]) for sp in ("train", "val", "test")},
        "disjoint_lexical_pools": True,
        "hard_test_records": sum(1 for r in records if r["group_id"].startswith("hard_")),
    }
    (DATA_DIR / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== СИНТЕТИЧЕСКИЙ КОРПУС СГЕНЕРИРОВАН И ПРОВЕРЕН ===")
    print(f"Всего записей: {stats['total_records']} | split: {stats['splits']} | negatives: {stats['negative_records_total']} {stats['negative_by_split']}")
    print(f"Всего сущностей: {stats['total_entities']}")
    for et in ENTITY_TYPES:
        print(f"  {et:14s}: total={ent_total[et]:3d} | train={ent_by_split['train'][et]:3d} | val={ent_by_split['val'][et]:2d} | test={ent_by_split['test'][et]:2d}")
    print("Проверка пересечений group_id между сплитами: 0 утечек (OK)")


if __name__ == "__main__":
    main()
