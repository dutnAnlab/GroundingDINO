import sys
import os
import numpy as np
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from groundingdino.util.inference import load_model, load_image, predict
import groundingdino.datasets.transforms as T
import torch
from PIL import Image
from torchvision.ops import box_convert
# from utils.geometry import Box

class GroundingDino:
    def __init__(self, config_path: str, weights_path: str, text_prompt: str = "logo", text_threshold: float = 0.05, box_threshold: float = 0.05, device: str = 'cpu'):
        self.model = load_model(config_path, weights_path, device=device)
        self.text_threshold = text_threshold
        self.box_threshold = box_threshold
        self.text_prompt = text_prompt
        self.device = device

    def _print_gpu_memory(self, stage=""):
        """In thông tin bộ nhớ GPU"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            print(f"[GPU] {stage} Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")

    def process_image_for_boxes(self, image_path, text=None):
        self._print_gpu_memory("Before processing")

        image_source, image = load_image(image_path)
        boxes, logits, phrases = predict(
            model=self.model,
            image=image,
            caption=self.text_prompt,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            device=self.device
        )

        self._print_gpu_memory("After predict()")

        h, w = image_source.shape[:2]
        image_area = h * w
        boxes = boxes * torch.Tensor([w, h, w, h])
        xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        print('boxes:', xyxy)
        print('phrases', phrases)
        print('logits', logits)
        prompt_keywords = set([p.strip().lower() for p in self.text_prompt.split(',')])
        print('prompt_keywords', prompt_keywords)
        
        valid_boxes = []
        valid_indexes = []
        for i, box in enumerate(xyxy):
            x1, y1, x2, y2 = [max(0, int(coord)) for coord in box]
            box = [x1,y1,x2,y2]
            
            phrase_words = set(phrases[i].lower().split())
            if not phrase_words & prompt_keywords:
                if phrases[i] not in prompt_keywords:
                    print(f'not valid labels. {phrase_words}, {phrases[i]}')
                    continue
            if self.text_prompt == 'logo':
                if self.__is_valid_logo(box=box, image_area=image_area):
                    valid_boxes.append(box)
            elif self.text_prompt == 'icons':
                if self.__is_valid_icon(box=box, image_area=image_area):
                    valid_boxes.append(box)
            elif self.text_prompt == 'characters':
                if self.__is_valid_character(logits[i]):
                    valid_boxes.append(box)
            elif self.text_prompt == 'label':
                if self.__is_valid_label(logits[i]):
                    valid_boxes.append(box)
            else:
                if self.__is_valid_products(logits[i]):
                    valid_boxes.append(box)
                    valid_indexes.append(i)
                
        if self.text_prompt == 'characters':
            valid_boxes = self.__filter_characters(valid_boxes, image_area)
            valid_boxes = self.__filter_inside_characters(valid_boxes)
        
        print(f'len(valid_boxes): {len(valid_boxes)}')

        peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            self._print_gpu_memory("After empty_cache")
            print(f"[GPU] Peak memory usage: {peak:.2f} MB")

        if len(self.text_prompt.split(',')) == 1:
            return valid_boxes
        else: 
            valid_labels = [phrases[i].lower() for i in valid_indexes]
            return valid_boxes, valid_labels

    def __is_valid_products(self, logit):
        return logit > 0.1
    
    def __filter_characters(self, boxes, image_area):
        valid_indexes = []
        for i, box in enumerate(boxes):
            x1,y1,x2,y2 = box
            box_area = (x2 - x1) * (y2 - y1)
            area_ratio = box_area / image_area
            if area_ratio < 0.9 and area_ratio > 0.01:
                valid_indexes.append(i)
        return [box for i, box in enumerate(boxes) if i in valid_indexes]
    
    def __is_valid_character(self, logit):
        return logit > 0.3
    
    def __is_valid_label(self, logit):
        return logit > 0.2
    
    def __is_valid_logo(self, box, image_area):
        x1,y1,x2,y2 = box
        area_ratio = ((x2 - x1) * (y2 - y1)) / image_area
        return area_ratio < 0.07
    
    def __is_valid_icon(self, box, image_area):
        x1,y1,x2,y2 = box
        area_ratio = ((x2 - x1) * (y2 - y1)) / image_area
        return area_ratio < 0.02
    
    def detect_boxes(self, image_path: str, text_prompt: str = "logo"):
        self.text_prompt = text_prompt
        return self.process_image_for_boxes(image_path)
    
    def detect_runpod(self, image: Image, text_prompt: str = "logo"):
        transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.text_prompt = text_prompt
        img = np.asarray(image)
        image_transformed, _ = transform(image, None)
        
        boxes, logits, phrases = predict(
            model=self.model,
            image=image_transformed,
            caption=self.text_prompt,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            device=self.device
        )

        h, w = img.shape[:2]
        image_area = h * w
        boxes = boxes * torch.Tensor([w, h, w, h])
        xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        print('boxes:', xyxy)
        print('phrases', phrases)
        print('logits', logits)
        prompt_keywords = set([p.strip().lower() for p in self.text_prompt.split(',')])
        print('prompt_keywords', prompt_keywords)
        
        valid_boxes = []
        valid_indexes = []
        for i, box in enumerate(xyxy):
            x1, y1, x2, y2 = [max(0, int(coord)) for coord in box]
            box = [x1,y1,x2,y2]
            
            phrase_words = set(phrases[i].lower().split())
            if not phrase_words & prompt_keywords:
                if phrases[i] not in prompt_keywords:
                    print(f'not valid labels. {phrase_words}, {phrases[i]}')
                    continue
            if self.text_prompt == 'logo':
                if self.__is_valid_logo(box=box, image_area=image_area):
                    valid_boxes.append(box)
            elif self.text_prompt == 'icons':
                if self.__is_valid_icon(box=box, image_area=image_area):
                    valid_boxes.append(box)
            elif self.text_prompt == 'label':
                if self.__is_valid_label(logits[i]):
                    valid_boxes.append(box)
            else:
                if self.__is_valid_products(logits[i]):
                    valid_boxes.append(box)
                    valid_indexes.append(i)
                
        print(f'len(valid_boxes): {len(valid_boxes)}')

        peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            self._print_gpu_memory("After empty_cache")
            print(f"[GPU] Peak memory usage: {peak:.2f} MB")

        if len(self.text_prompt.split(',')) == 1:
            return valid_boxes
        else: 
            valid_labels = [phrases[i].lower() for i in valid_indexes]
            return valid_boxes, valid_labels
