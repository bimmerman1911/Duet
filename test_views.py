import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import numpy as np
from PIL import Image

import portrait_motion as motion
import views
import enhance


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.info = {k: np.zeros((1, 66)) for k in ('pitch', 'yaw', 'roll')}
        self.info.update(kp=np.arange(63, dtype=np.float32).reshape(1, 63) / 100,
                         exp=np.zeros((1, 63), dtype=np.float32),
                         scale=np.array([[1.25]]), t=np.array([[.2, -.3, 5]]))

    def test_source_pose_and_translation(self):
        logits = np.zeros(66)
        logits[42] = 1000
        self.assertAlmostEqual(motion.degrees(logits), 28.5)
        expected = 1.25 * self.info['kp'].reshape(1, 21, 3) + [.2, -.3, 0]
        np.testing.assert_allclose(motion.keypoints(self.info), expected, atol=1e-6)
        np.testing.assert_allclose(motion.rotation(10, -5, 0) @ motion.rotation(10, -5, 0).T,
                                   np.eye(3), atol=1e-6)
        self.assertEqual(motion.turn(25, 18), 32)
        self.assertEqual(motion.turn(-25, -18), -32)
        self.assertEqual(motion.turn(-25, 18), -7)

    def test_independent_edits_and_milder_retries(self):
        source = motion.keypoints(self.info)
        views_out = []
        for name, pose in motion.POSES:
            with self.subTest(name=name):
                normal = motion.keypoints(self.info, pose)
                mild = motion.keypoints(self.info, pose, .5)
                self.assertEqual(normal.shape, (1, 21, 3))
                self.assertEqual(normal.dtype, np.float32)
                self.assertLess(np.linalg.norm(mild - source), np.linalg.norm(normal - source))
                self.assertFalse(any(np.allclose(x, normal) for x in views_out))
                views_out.append(normal)
        np.testing.assert_array_equal(motion.keypoints(self.info), source)
        self.assertFalse(self.info['exp'].any())

    def test_decoder_pixels_reach_viewer_at_native_resolution(self):
        # A one-pixel stripe pattern would be lost in a 256 px intermediate.
        pixels = np.zeros((512, 512, 3), dtype=np.float32)
        pixels[:, ::2, :] = 1
        animator = motion.Animator.__new__(motion.Animator)
        animator.device = 'cpu'
        animator.info = self.info
        animator.source = MagicMock()
        animator.features = MagicMock()
        animator.models = {k: MagicMock() for k in (
            'warping_module', 'spade_generator', 'stitching_retargeting_module')}
        rgb = animator.models['spade_generator'].return_value[0]
        rgb.permute.return_value.float.return_value.cpu.return_value.numpy.return_value = pixels
        with patch.dict('sys.modules', {'torch': MagicMock()}):
            result = animator.draw(motion.POSES[0][1], 1)
        self.assertEqual(result.size, (512, 512))
        np.testing.assert_array_equal(np.asarray(result), pixels * 255)

    def test_xpu_failure_reencodes_once_and_retries_same_pose(self):
        animator = motion.Animator.__new__(motion.Animator)
        animator.device = 'xpu'
        animator.status = MagicMock()
        animator._encode = MagicMock()
        animator._draw = MagicMock(side_effect=[NotImplementedError('xpu'), 'image', RuntimeError()])
        pose = motion.POSES[0][1]
        with patch('sys.stderr'):
            self.assertEqual(animator.draw(pose, .75), 'image')
        self.assertEqual(animator.device, 'cpu')
        self.assertEqual(animator._draw.call_args_list, [call(pose, .75)] * 2)
        with self.assertRaises(RuntimeError):
            animator.draw(pose, .75)
        animator._encode.assert_called_once_with()


class ViewTests(unittest.TestCase):
    def test_face_reference_bounds(self):
        for x,y in [(0,0),(50,100),(450,505)]:
            left,top,right,bottom=views.face_box((512,640),(x,y,120,165))
            self.assertEqual(right-left,bottom-top)
            self.assertTrue(0<=left<right<=512 and 0<=top<bottom<=640)

    def test_screened_retries(self):
        with tempfile.TemporaryDirectory() as folder, patch('views.status'):
            root=Path(folder)
            screen=MagicMock()
            screen.accepts.side_effect=[False,True,True,True]+[False]*15
            faces=MagicMock()
            faces.locate.side_effect=[(None,np.array([0.,1.])),(None,np.array([.8,.6])),(None,np.array([.8,.6]))]
            animator=MagicMock()
            animator.draw.return_value=Image.new('RGB',(512,512))
            views.render(root,np.array([1.,0.]),faces,screen,lambda: animator,lambda image: image)
            self.assertEqual(list(root.iterdir()),[root/'0.jpg'])
            self.assertEqual(faces.locate.call_count,3)
            self.assertEqual(animator.draw.call_count,18)
            self.assertEqual([c.args[1] for c in animator.draw.call_args_list[:3]],[1,.75,.5])
            # Resuming must reject duplicates of a cached frame, even when
            # identity and content checks both pass.
            screen.accepts.side_effect=None
            screen.accepts.return_value=True
            faces.locate.side_effect=None
            faces.locate.return_value=(None,np.array([1.,0.]))
            animator.draw.reset_mock()
            views.render(root,np.array([1.,0.]),faces,screen,lambda: animator,lambda image: image)
            self.assertEqual(animator.draw.call_count,15)
            self.assertEqual(list(root.iterdir()),[root/'0.jpg'])

    def test_worker_settings(self):
        with tempfile.TemporaryDirectory() as folder, patch('views.status') as status:
            root=Path(folder)
            Image.new('RGB',(512,640)).save(root/'source.jpg')
            with patch.dict(os.environ,DUET_DEVICE='xpu',DUET_VIEWS_DEVICE='cpu'), \
                 patch.dict('sys.modules',{'torch':MagicMock()}), \
                 patch.object(views,'Screen') as screen, patch.object(views,'Faces') as faces, \
                 patch.object(views,'Enhancer') as upscaler,patch.object(views,'Animator') as animator:
                upscaler.return_value.side_effect=lambda img: img.resize((768,768))
                faces.return_value.locate.return_value=('face',np.array([1.,0.]))
                draw=animator.return_value.draw
                draw.side_effect=[Image.new('RGB',(512,512),(i*25,0,0)) for i in range(6)]
                views.main(root)
                animator.assert_called_once_with('face','cpu',status)
                self.assertEqual(screen.return_value.accepts.call_count,12)
                self.assertEqual(upscaler.return_value.call_count,6)
                self.assertEqual(draw.call_args_list,[call(p,1.) for _,p in views.POSES])
            self.assertEqual(len(list(root.glob('?.jpg'))),6)
            self.assertNotEqual(views.CACHE,views.NATIVE_CACHE)
            with Image.open(root/'0.jpg') as preview:
                self.assertEqual(preview.size,(768,768))

    def test_blend_keeps_most_of_source(self):
        image = enhance.blend(Image.new('RGB',(512,512),(10,20,30)),
                              Image.new('RGB',(2048,2048),(110,120,130)))
        self.assertEqual(image.size,(768,768))
        self.assertEqual(image.getpixel((300,300)),(50,60,70))

    def test_existing_views_and_failed_enhancement(self):
        with tempfile.TemporaryDirectory() as tmp, patch('views.status'):
            folder = Path(tmp)/views.CACHE
            old = Path(tmp)/views.NATIVE_CACHE
            folder.mkdir()
            old.mkdir()
            for i in range(6):
                Image.new('RGB',(512,512),(20+i*30,40,50)).save(old/f'{i}.jpg')
            screen, faces, factory = MagicMock(), MagicMock(), MagicMock()
            reference = np.array([1.,0.])
            faces.locate.return_value = (None,reference)
            screen.accepts.side_effect = lambda img: img.width==512
            upscale = lambda img: img.resize((768,768))
            views.render(folder,reference,faces,screen,factory,upscale)
            self.assertEqual(len(list(folder.glob('*.base.jpg'))),6)
            self.assertFalse((folder/'0.jpg').exists())
            screen.accepts.side_effect = None
            screen.accepts.return_value = True
            views.render(folder,reference,faces,screen,factory,upscale)
            factory.assert_not_called()
            self.assertFalse(list(folder.glob('*.base.jpg')))
            self.assertEqual(len(list(folder.glob('?.jpg'))),6)

    def test_upscaler_retries_on_cpu(self):
        up = enhance.Enhancer.__new__(enhance.Enhancer)
        up.device = 'xpu'
        up.status = MagicMock()
        image = Image.new('RGB',(512,512))
        up._run = MagicMock(side_effect=[RuntimeError('unsupported'),image])
        with patch('sys.stderr'):
            self.assertEqual(up(image).size,(768,768))
        self.assertEqual(up.device,'cpu')
        self.assertEqual(up._run.call_count,2)

    def test_no_single_face_stops_before_loading_models(self):
        with tempfile.TemporaryDirectory() as folder, patch('views.status'):
            root=Path(folder)
            Image.new('RGB',(512,640)).save(root/'source.jpg')
            with patch.dict('sys.modules',{'torch':MagicMock()}), \
                 patch.object(views,'Faces') as faces, patch.object(views,'Enhancer') as upscaler,patch.object(views,'Animator') as animator:
                upscaler.return_value.side_effect=lambda img: img.resize((768,768))
                faces.return_value.locate.return_value=None
                with self.assertRaises(SystemExit) as exc:
                    views.main(root)
                self.assertEqual(exc.exception.code,2)
                animator.assert_not_called()

    def test_xpu_failure_while_encoding(self):
        animator = motion.Animator.__new__(motion.Animator)
        animator.device = 'xpu'
        animator.status = MagicMock()
        animator._encode = MagicMock(side_effect=[RuntimeError('unsupported XPU kernel'), None])
        with patch('sys.stderr'):
            animator._with_fallback()
        self.assertEqual(animator.device, 'cpu')
        self.assertEqual(animator._encode.call_count, 2)
