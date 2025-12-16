import numpy as np
from vision_test import process_frame


class FakeTensor:
    def __init__(self, value):
        self._value = value

    def cpu(self):
        return self

    def numpy(self):
        return [self._value]


class FakeBox:
    def __init__(self, cls, conf):
        self.cls = FakeTensor(cls)
        self.conf = FakeTensor(conf)


class FakeResult:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class FakeModel:
    def __init__(self, results):
        self._results = results

    def __call__(self, frame, verbose=False, stream=True):
        # Simulate the streaming iterator returned by ultralytics
        for r in self._results:
            yield r


def test_process_frame_filters_by_confidence():
    names = {0: 'person', 1: 'cat'}
    boxes = [FakeBox(0, 0.6), FakeBox(1, 0.4)]
    results = [FakeResult(boxes, names)]
    model = FakeModel(results)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    detections = process_frame(model, frame, conf_thresh=0.5)

    assert detections == [('person', 0.6)]


def test_process_frame_multiple_results():
    names = {0: 'person'}
    r1 = FakeResult([FakeBox(0, 0.7)], names)
    r2 = FakeResult([FakeBox(0, 0.8)], names)
    model = FakeModel([r1, r2])
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    detections = process_frame(model, frame, conf_thresh=0.5)

    assert detections == [('person', 0.7), ('person', 0.8)]
