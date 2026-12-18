"""تصنيف نوع الحيوان (ImageNet) مع تقييد الاختيار على فئات قريبة من الفئة العامة."""
import os

import cv2
import numpy as np

from ..imutil import letterbox, softmax

# نطاقات فهارس ImageNet لكل فئة عامة في COCO
COARSE_RANGES = {
    "bird": [(7, 24), (80, 100), (127, 146)],
    "cat": [(281, 293)],
    "dog": [(151, 275)],
    "horse": [(339, 339), (340, 340)],
    "sheep": [(348, 353)],
    "cow": [(345, 347)],
    "bear": [(294, 297), (388, 388)],
    "elephant": [(385, 386)],
    "zebra": [(340, 340)],
    "giraffe": [],
}
ANIMAL_MAX_INDEX = 397  # الفهارس 0..397 حيوانات في ImageNet-1k

COARSE_AR = {
    "bird": "طائر", "cat": "قط", "dog": "كلب", "horse": "حصان", "sheep": "خروف",
    "cow": "بقرة", "bear": "دب", "elephant": "فيل", "zebra": "حمار وحشي", "giraffe": "زرافة",
}

ARABIC_SPECIES = {
    "tabby": "قط مخطط", "tabby_cat": "قط مخطط", "tiger_cat": "قط بري", "persian_cat": "قط شيرازي", "siamese_cat": "قط سيامي",
    "egyptian_cat": "قط مصري", "cougar": "أسد الجبل", "lynx": "وشق", "leopard": "نمر", "snow_leopard": "نمر الثلج",
    "jaguar": "جاكوار", "lion": "أسد", "tiger": "نمر", "cheetah": "فهد",
    "chihuahua": "شيواوا", "pekinese": "كلب بكيني", "golden_retriever": "غولدن ريتريفر", "labrador_retriever": "لابرادور",
    "german_shepherd": "راعي ألماني", "bulldog": "بولدوغ", "pug": "باغ", "beagle": "بيغل", "husky": "هاسكي",
    "poodle": "بودل", "rottweiler": "روتweiler", "doberman": "دوبرمان", "boxer": "كلب ملاكم", "dalmatian": "دلماسي",
    "cocker_spaniel": "كوكر سبانييل", "border_collie": "كولي", "saluki": "سلوقي", "greyhound": "كلب سلوقي",
    "timber_wolf": "ذئب", "white_wolf": "ذئب أبيض", "red_wolf": "ذئب أحمر", "coyote": "قيوط", "hyena": "ضبع",
    "red_fox": "ثعلب أحمر", "arctic_fox": "ثعلب قطبي", "grey_fox": "ثعلب رمادي", "kit_fox": "ثعلب صغير",
    "brown_bear": "دب بني", "american_black_bear": "دب أسود", "ice_bear": "دب قطبي", "sloth_bear": "دب كسلان",
    "giant_panda": "باندا", "lesser_panda": "باندا أحمر",
    "sorrel": "حصان", "zebra": "حمار وحشي", "hog": "خنزير", "wild_boar": "خنزير بري", "warthog": "خنزير بري أفريقي",
    "hippopotamus": "فرس النهر", "ox": "ثور", "water_buffalo": "جاموس الماء", "bison": "بيسون", "ram": "كبش",
    "bighorn": "كبش الجبال", "ibex": "وعل", "hartebeest": "حمر الوحش", "impala": "إمبالا", "gazelle": "غزال",
    "arabian_camel": "جمل عربي", "llama": "لاما", "indian_elephant": "فيل هندي", "african_elephant": "فيل أفريقي",
    "cock": "ديك", "hen": "دجاجة", "ostrich": "نعامة", "duck": "بط", "drake": "بط ذكر", "goose": "إوزة",
    "black_swan": "بجعة سوداء", "white_stork": "لقلق", "flamingo": "نحام", "peacock": "طاووس",
    "great_grey_owl": "بومة", "bald_eagle": "نسر", "vulture": "نسر", "african_grey": "ببغاء", "macaw": "مكاو",
    "hummingbird": "طائر الطنان", "king_penguin": "بطريق", "pelican": "بجع", "jay": "قيق", "magpie": "عقعق",
    "toucan": "طوقان", "albatross": "قطرس", "house_finch": "عصفور", "brambling": "عصفور", "goldfinch": "حسون",
    "robin": "أبو الحناء", "bulbul": "بلبل", "chickadee": "قرقف", "kite": "حدأة", "hen": "دجاجة",
    "green_lizard": "سحلية", "iguana": "إغوانا", "chameleon": "حرباء", "cobra": "كوبرا", "rattlesnake": "أفعى الجرس",
    "sea_turtle": "سلحفاة بحرية", "tortoise": "سلحفاة", "crocodile": "تمساح", "american_alligator": "تمساح أمريكي",
    "hare": "أرنب", "wood_rabbit": "أرنب", "angora_rabbit": "أرنب أنغورا", "hamster": "هامستر",
    "guinea_pig": "خنزير غيني", "squirrel": "سنجاب", "chipmunk": "سنجاب مخطط", "porcupine": "نيص", "beaver": "قندس",
    "marmot": "مرموط", "meerkat": "ميركات", "mongoose": "نمس", "wallaby": "ولب", "koala": "كوالا", "wombat": "ومبت",
    "platypus": "خلد الماء", "echidna": "قنفذ", "gorilla": "غوريلا", "chimpanzee": "شمبانزي", "orangutan": "أورانغوتان",
    "gibbon": "جيبون", "baboon": "بابون", "macaque": "مكاك", "langur": "لانغور", "capuchin": "كابوتشين",
    "howler": "قرد عواء", "spider_monkey": "قرد عنكبوتي", "squirrel_monkey": "قرد سنجابي", "marmoset": "مارموست",
    "titi": "تيتي", "indri": "إندري", "proboscis_monkey": "قرد الخرطوم", "siamang": "سيامنغ",
}


def load_imagenet_names(model_dir, session=None):
    """أسماء فئات ImageNet: من ملف نصي أو من بيانات النموذج."""
    p = os.path.join(model_dir, "imagenet_names.txt")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            names = [ln.strip() for ln in f if ln.strip()]
        if len(names) == 1000:
            return names
    if session is not None and getattr(session, "metadata", None):
        raw = session.metadata.get("names")
        if raw:
            import ast
            d = ast.literal_eval(raw)
            return [d[i] for i in range(len(d))]
    return [f"class_{i}" for i in range(1000)]


def _key(name):
    return name.lower().replace(" ", "_").replace("-", "_")


class SpeciesClassifier:
    def __init__(self, session, names, imgsz=224):
        self.s = session
        self.names = list(names)
        self.imgsz = int(imgsz)
        self._ar = {_key(k): v for k, v in ARABIC_SPECIES.items()}
        self._animals = np.zeros(len(self.names), bool)
        self._animals[: min(ANIMAL_MAX_INDEX + 1, len(self.names))] = True

    def classify(self, bgr, coarse=None):
        """يعيد (الاسم الإنجليزي، الاحتمال، الاسم العربي)."""
        if bgr is None or bgr.size == 0:
            return "", 0.0, ""
        img, _, _ = letterbox(bgr, (self.imgsz, self.imgsz), scaleup=True)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = np.squeeze(self.s.run({self.s.input_name: x})[0]).astype(np.float64)
        if out.min() < 0 or abs(out.sum() - 1) > 0.05:
            out = softmax(out)
        mask = np.zeros(len(self.names), bool)
        ranges = COARSE_RANGES.get(coarse or "", [])
        if ranges:
            for a, b in ranges:
                mask[a:b + 1] = True
        if not mask.any():
            mask = self._animals
        if not mask.any():
            mask[:] = True
        probs = np.where(mask, out, -1.0)
        i = int(probs.argmax())
        name = self.names[i]
        ar = self._ar.get(_key(name)) or COARSE_AR.get(coarse or "", "")
        return name, float(out[i]), ar
