import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import views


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
            screen.accepts.side_effect=[False,True,True]+[False]*15
            faces=MagicMock()
            faces.locate.side_effect=[(None,np.array([0.,1.])),(None,np.array([.8,.6]))]
            draw=MagicMock(return_value=Image.new('RGB',(256,256)))
            views.render(root,np.array([1.,0.]),{},faces,screen,draw)
            self.assertEqual(list(root.iterdir()),[root/'0.jpg'])
            self.assertEqual(faces.locate.call_count,2)
            self.assertEqual(draw.call_count,18)
            screen.accepts.side_effect=None
            screen.accepts.return_value=False
            draw.reset_mock()
            views.render(root,np.array([1.,0.]),{},faces,screen,draw)
            self.assertEqual(draw.call_count,15)
            self.assertTrue(all('fully clothed' in c.args[0] for c in draw.call_args_list))

    def test_worker_settings(self):
        with tempfile.TemporaryDirectory() as folder, patch('views.status'):
            root=Path(folder)
            Image.new('RGB',(512,640)).save(root/'source.jpg')
            (root/'source.json').write_text(json.dumps(dict(gender='women',age=36)))
            pipe=MagicMock()
            pipe.return_value.images=[Image.new('RGB',(256,256))]
            vectors=[np.eye(7)[0]]+[.6*np.eye(7)[0]+.8*np.eye(7)[i] for i in range(1,7)]
            with patch.dict(os.environ,DUET_DEVICE='cpu'), patch.dict('sys.modules',{'torch':MagicMock()}), \
                 patch.object(views,'Screen') as screen, patch.object(views,'Faces') as faces, \
                 patch.object(views,'prepare',return_value=(pipe,['embedding'])) as prepare:
                faces.return_value.locate.side_effect=[('face',v) for v in vectors]
                views.main(root)
                prepare.assert_called_once_with('face','cpu')
                self.assertEqual(screen.return_value.accepts.call_count,6)
            self.assertEqual(len(list(root.glob('?.jpg'))),6)
            self.assertEqual(len(set(c.args[0] for c in pipe.call_args_list)),6)
            for c in pipe.call_args_list:
                self.assertEqual((c.kwargs['width'],c.kwargs['height'],c.kwargs['num_inference_steps']),(256,256,14))
                self.assertIn('36 year old adult woman',c.args[0])
                self.assertEqual(c.kwargs['ip_adapter_image_embeds'],['embedding'])
                self.assertIn('nudity',c.kwargs['negative_prompt'])
