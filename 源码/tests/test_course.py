"""Unified course adapters: original-version semantics, input guards and safe files."""
from __future__ import annotations
import copy
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from fastapi.testclient import TestClient
from backend.api import create_app
from backend.course import FILES, catalog, file_path, _material_path
from backend.schemas import LabTwoTask
from backend.worker import preset_case
from experiments.lab01.service import read_dataset, run_task as one
from experiments.lab02.service import run_task as two
ROOT=Path(__file__).resolve().parents[1]

class CourseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(create_app())
        cls.snapshot=one({'task':'snapshot'})
        cls.original=one({'task':'rules','source':'P1','target':'C3'})
        cls.payload=LabTwoTask(case=preset_case('base'),task='deterministic').model_dump()

    def test_catalog_has_requirement_entries_and_code_positions(self):
        value=self.client.get('/api/course').json()
        self.assertEqual([l['id'] for l in value['labs']],['lab01','lab02','lab03','lab04','lab05'])
        self.assertEqual([len(l['modules']) for l in value['labs']],[4,5,4,3,5])
        for lab in value['labs']:
            self.assertTrue((ROOT/lab['code']).is_dir())
            self.assertTrue(all(m['requirement'] and m['description'] for m in lab['modules']))

    def test_catalog_modules_are_experiment_tasks_not_submission_checklists(self):
        value=self.client.get('/api/course').json()
        expected={
            'lab01':['representation','industry','demo','limitations'],
            'lab02':['modeling','deterministic','uncertain','optimization','hybrid'],
            'lab03':['search','optimization','assistant','evaluation'],
            'lab04':['inference','protocol','evaluation'],
            'lab05':['comparison','curves','cases','protocol','improvements'],
        }
        for lab in value['labs']:
            self.assertEqual([module['id'] for module in lab['modules']],expected[lab['id']])
            for module in lab['modules']:
                self.assertNotIn('成果',module['title'])
                self.assertNotIn('提交',module['title'])

    def test_raw_case_validation_has_no_inference_or_result_fields(self):
        source={'case':preset_case('base'),'completeness':{'holdings':True,'trades':True,'guarantees':True,'registry':False}}
        with patch.object(self.client.app.state.inference,'analyze',side_effect=AssertionError('Raw validation must not infer')) as infer:
            response=self.client.post('/api/cases/validate',json=source)
            self.assertEqual(response.status_code,200,response.text)
            infer.assert_not_called()
        value=response.json()
        self.assertEqual(set(value),{'id','case','completeness'})
        self.assertEqual(value['case'],source['case'])
        self.assertFalse(value['completeness']['registry'])
        for key in ('decisions','provenance','score','derived_edges','parameters'):
            self.assertNotIn(key,value)

    def test_raw_case_validation_rejects_bad_graph_and_experiment_arguments(self):
        source={'case':preset_case('base')}
        invalid=copy.deepcopy(source);invalid['case']['holdings'][0]['target']='MISSING'
        duplicate=copy.deepcopy(source);duplicate['case']['entities'].append(duplicate['case']['entities'][0])
        for payload in (invalid,duplicate,{**source,'method':'hybrid_locked'},{**source,'label':1},{**source,'completeness':{'holdings':'false'}}):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post('/api/cases/validate',json=payload).status_code,422)
        self.assertEqual(self.client.post('/api/cases/validate',content='{}',headers={'content-type':'text/plain'}).status_code,415)

    def test_raw_case_validation_does_not_write_source_data(self):
        before={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT/'data/raw').glob('*.csv')}
        changed=preset_case('base');changed['holdings'][0]['ratio']=.01
        response=self.client.post('/api/cases/validate',json={'case':changed})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(before,{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT/'data/raw').glob('*.csv')})

    def test_lab01_snapshot_exposes_original_guard_conditions(self):
        by_name={rule['name']:rule for rule in self.snapshot['rules']}
        self.assertTrue(all(rule['guard_complete'] for rule in self.snapshot['rules']))
        self.assertEqual(by_name['R1']['guard_conditions'],['?r > 0.5'])
        self.assertEqual(by_name['R2']['guard_conditions'],['?rel = "配偶"'])
        self.assertEqual(by_name['R3']['guard_conditions'],['?r1 ≥ ?r2','(?r1 + ?r2) > 0.5'])
        self.assertEqual(by_name['R6']['guard_conditions'],[])

    def test_lab01_preserves_original_rules_not_lab02_rules(self):
        self.assertEqual(self.snapshot['stats']['rules'],15)
        self.assertEqual(self.original['stats'],dict(entities=16,raw_relations=25,input_facts=53,rules=15,cycles=17,total_facts=135,added_facts=82,added_relations=9))
        self.assertTrue(self.original['proved'])
        self.assertEqual(len(self.client.get('/api/rules').json()['items']),27)

    def test_knowledge_enhancement_never_changes_input_csv(self):
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data/raw').glob('*.csv')}
        value=one({'task':'rules','source':'P3','target':'C3'})
        self.assertFalse(value['proved'])
        self.assertEqual(value['proof'],[])
        self.assertEqual(self.snapshot['stats']['raw_relations'],25)
        self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data/raw').glob('*.csv')})

    def test_frame_defaults_and_override_are_distinguished(self):
        frame=next(f for f in self.original['frames_before'] if f['id']=='C3')
        self.assertEqual(next(s for s in frame['slots'] if s['name']=='实际控制人')['value'],'未识别')
        changed=next(f for f in self.original['frames_after'] if f['id']=='C3')
        slot=next(s for s in changed['slots'] if s['name']=='实际控制人')
        self.assertEqual(slot['value'],'王建国');self.assertFalse(slot['inherited'])

    def test_lab01_simple_path_equity_and_cutoff(self):
        value=one({'task':'penetration','target':'C3','max_depth':10})
        owner=next(o for o in value['owners'] if o['owner']=='P1')
        self.assertAlmostEqual(owner['ratio'],.342)
        cut=one({'task':'penetration','target':'C3','max_depth':1})
        self.assertFalse(any(o['beneficial'] for o in cut['owners']))
        self.assertEqual(set(value['holding_cycles'][0]),{'C6','C7','C8'})

    def test_shortest_relation_path_preserves_arrows_and_same_endpoint(self):
        value=one({'task':'path','source':'C3','target':'C9'})
        self.assertTrue(value['path']);self.assertEqual(value['path'][0][0],'C3');self.assertEqual(value['path'][-1][2],'C9')
        self.assertTrue(all(s[3] in ('→','←') for s in value['path']))
        self.assertEqual(one({'task':'path','source':'P1','target':'P1'})['path'],[])

    def test_source_dataset_is_same_case(self):
        data=read_dataset();case=preset_case('base')
        self.assertEqual(len(data['persons'])+len(data['companies']),len(case['entities']))
        self.assertEqual(data['holdings'],[(h['holder'],h['target'],h['ratio']) for h in case['holdings']])

    def test_modeling_preserves_formula_and_fact_sources(self):
        result=two({**self.payload,'task':'modeling'})
        self.assertIn('Holds',result['fact_counts'])
        self.assertTrue(all(f['source'] and f['formula'] for f in result['facts']))
        self.assertTrue(result['derived_facts'])

    def test_deterministic_forward_backward_have_same_goal_and_proof(self):
        result=two(self.payload)
        self.assertTrue(result['proved']);self.assertTrue(result['equivalent'])
        self.assertTrue(result['forward_proof']);self.assertTrue(result['backward_proof'])
        negative=two({**self.payload,'source':'P3'})
        self.assertFalse(negative['proved']);self.assertEqual(negative['forward_proof'],[])

    def test_uncertain_scores_match_existing_models_and_keep_unknown(self):
        from backend.worker import load_model
        from experiments.lab02.hybrid.pipeline import prepare_case
        from core.kb.graph_io import case_from_dict
        result=two({**self.payload,'task':'uncertain'})
        context=prepare_case(case_from_dict(self.payload['case']))
        model=load_model('manual')
        self.assertAlmostEqual(result['bayes']['score'],model.bayes.predict(context.observations['C3']))
        self.assertAlmostEqual(result['fuzzy']['score'],model.fuzzy.predict(context.observations['C3']))
        partial=two({**self.payload,'task':'uncertain','completeness':dict(holdings=True,trades=True,guarantees=True,registry=False)})
        self.assertIsNone(partial['observation']['values']['opacity'])

    def test_hybrid_does_not_change_score_or_discard_proofs(self):
        result=two({**self.payload,'task':'hybrid'})
        self.assertEqual(len(result['decisions']),3)
        a,b,c=result['decisions'];self.assertEqual(a['score'],b['score']);self.assertEqual(b['score'],c['score'])
        self.assertFalse(a['review_required']);self.assertTrue(b['review_required'])
        self.assertTrue(all(d['proofs'] for d in result['decisions']))

    def test_resolution_is_independent_and_rejects_missing_case_input(self):
        result=two({**self.payload,'task':'resolution'})
        self.assertTrue(result['proved']);self.assertEqual(result['status'],'proved');self.assertTrue(result['proof'])
        changed=copy.deepcopy(self.payload);changed['task']='resolution';changed['case']['holdings']=[h for h in changed['case']['holdings'] if (h['holder'],h['target'])!=('C2','C3')]
        with self.assertRaises(ValueError):two(changed)

    def test_input_guards_reject_paths_labels_unknown_tasks_and_large_depth(self):
        for payload in ({'task':'python'},{'task':'rules','path':'C:/secret'},{'task':'penetration','max_depth':99},{'task':'rules','source':True}):
            self.assertEqual(self.client.post('/api/labs/lab01/run',json=payload).status_code,422)
        bad={**self.payload,'label':1}
        self.assertEqual(self.client.post('/api/labs/lab02/run',json=bad).status_code,422)
        self.assertEqual(self.client.post('/api/labs/lab02/run',json={**self.payload,'model_source':'../../secret'}).status_code,422)

    def test_file_allowlist_and_bytes_match_fixture(self):
        # 下载接口测的是白名单与响应字节，不应依赖提交包之外的真实课程报告。
        with tempfile.TemporaryDirectory(prefix='equity_download_tests_') as directory:
            root=Path(directory).resolve()
            report=root/FILES['lab01']['report'][1]
            report.parent.mkdir(parents=True)
            report.write_bytes(b'isolated download fixture')
            with patch('backend.course.ROOT',root):
                path=file_path('lab01','report');response=self.client.get('/api/course/files/lab01/report')
                self.assertEqual(response.status_code,200);self.assertEqual(response.content,path.read_bytes())
                for url in ('/api/course/files/lab99/report','/api/course/files/lab01/unknown','/api/course/files/lab02/report','/api/course/files/lab01/%2e%2e%2fmain.py'):
                    self.assertEqual(self.client.get(url).status_code,404)
                self.assertIn('attachment',response.headers['content-disposition'])

    def test_lab01_catalog_lists_only_existing_files(self):
        lab=next(l for l in catalog()['labs'] if l['id']=='lab01')
        expected={identifier for identifier,(_,relative,_) in FILES['lab01'].items() if _material_path(relative).is_file()}
        self.assertEqual({file['id'] for file in lab['files']},expected)
        self.assertTrue(all(file['available'] and _material_path(file['path']).is_file() for file in lab['files']))

    def test_lab01_deleted_file_is_removed_without_placeholder(self):
        with tempfile.TemporaryDirectory(prefix='equity_materials_tests_') as directory:
            root=Path(directory).resolve()
            self.assertEqual(root.parent,Path(tempfile.gettempdir()).resolve())
            self.assertTrue(root.name.startswith('equity_materials_tests_'))
            kept=root/FILES['lab01']['report'][1]
            removed=root/FILES['lab01']['demo-video'][1]
            kept.parent.mkdir(parents=True,exist_ok=True)
            kept.write_bytes(b'retained report')
            removed.write_bytes(b'temporary demo video')
            with patch('backend.course.ROOT',root):
                before=next(l for l in catalog()['labs'] if l['id']=='lab01')
                self.assertEqual({file['id'] for file in before['files']},{'report','demo-video'})
                self.assertTrue(removed.resolve().is_relative_to(root))
                removed.unlink()
                after=next(l for l in catalog()['labs'] if l['id']=='lab01')
                self.assertEqual([file['id'] for file in after['files']],['report'])
                with self.assertRaises(FileNotFoundError):file_path('lab01','demo-video')
                lab02=next(l for l in catalog()['labs'] if l['id']=='lab02')
                self.assertIn('report',{file['id'] for file in lab02['files']})
                self.assertFalse(next(file for file in lab02['files'] if file['id']=='report')['available'])

    def test_lab01_empty_retained_inventory_is_allowed(self):
        with tempfile.TemporaryDirectory(prefix='equity_materials_tests_') as directory:
            with patch('backend.course.ROOT',Path(directory).resolve()):
                lab=next(l for l in catalog()['labs'] if l['id']=='lab01')
                self.assertEqual(lab['files'],[])

    def test_lab02_materials_dont_claim_report_and_slides_are_done(self):
        with tempfile.TemporaryDirectory(prefix='equity_catalog_tests_') as directory:
            root=Path(directory).resolve()
            with patch('backend.course.ROOT',root):
                lab=next(l for l in catalog()['labs'] if l['id']=='lab02')
                self.assertTrue(all(not f['available'] for f in lab['files']))
                innovation=root/FILES['lab02']['innovation'][1]
                innovation.parent.mkdir(parents=True)
                innovation.write_bytes(b'temporary innovation document fixture')
                lab=next(l for l in catalog()['labs'] if l['id']=='lab02')
                self.assertFalse(next(f for f in lab['files'] if f['id']=='report')['available'])
                self.assertFalse(next(f for f in lab['files'] if f['id']=='slides')['available'])
                self.assertTrue(next(f for f in lab['files'] if f['id']=='innovation')['available'])

    def test_material_registry_matches_retained_submission_files(self):
        self.assertEqual(set(FILES['lab01']), {'report','slides','presentation-video','demo-video'})
        self.assertEqual(set(FILES['lab02']), {'report','slides','innovation','presentation-video','demo-video'})
        self.assertEqual(set(FILES['lab05']), {'report','slides','slides-pdf','presentation-video','demo-video'})
        submission_folders = {'lab01': 'lab1', 'lab02': 'lab2', 'lab03': 'lab3', 'lab04': 'lab4', 'lab05': 'lab5'}
        for lab, files in FILES.items():
            for _, relative, _ in files.values():
                self.assertTrue(relative.startswith('deliverables/'+submission_folders[lab]+'/'))
                self.assertIn(Path(relative).suffix,{'.docx','.pptx','.mp4','.md','.pdf','.vtt','.jpg'})

    def test_submission_groups_follow_the_two_platforms(self):
        self.assertEqual(FILES['lab02']['report'][1], 'deliverables/lab2/第33组_人工智能推理实验报告.docx')
        self.assertEqual(FILES['lab02']['innovation'][1], 'deliverables/lab2/第33组_创新点说明.docx')
        self.assertEqual(FILES['lab03']['report'][1], 'deliverables/lab3/第33组_实验三_实验报告.docx')
        self.assertEqual(FILES['lab03']['demo-video'][1], 'deliverables/lab3/第4组_实验三_Demo.mp4')
        self.assertEqual(FILES['lab03']['slides'][1], 'deliverables/lab3/第4组_企业股权知识图谱多跳智能设计.pptx')

    def test_sibling_deliverables_resolve_from_source_folder(self):
        with tempfile.TemporaryDirectory(prefix='equity_material_siblings_') as directory:
            root=Path(directory);source=root/'源码';source.mkdir()
            report=root/FILES['lab03']['report'][1]
            report.parent.mkdir(parents=True);report.write_bytes(b'report fixture')
            with patch('backend.course.ROOT',source):
                self.assertEqual(file_path('lab03','report'),report.resolve())
                lab=next(row for row in catalog()['labs'] if row['id']=='lab03')
                self.assertTrue(next(row for row in lab['files'] if row['id']=='report')['available'])

    def test_source_folder_runs_without_sibling_materials(self):
        with tempfile.TemporaryDirectory(prefix='equity_source_only_') as directory:
            source=Path(directory)/'源码';source.mkdir()
            with patch('backend.course.ROOT',source):
                self.assertEqual(len(catalog()['labs']),5)
                with self.assertRaises(FileNotFoundError):file_path('lab03','report')

    def test_retired_lab04_materials_are_absent_from_catalog_and_downloads(self):
        self.assertEqual(FILES['lab04'], {})
        lab=next(row for row in self.client.get('/api/course').json()['labs'] if row['id']=='lab04')
        self.assertEqual(lab['files'], [])
        for identifier in ('report', 'slides', 'demo-video', 'presentation-video',
                           'current-report-pdf', 'current-report-word', 'current-slides',
                           'current-demo-video', 'current-presentation-video',
                           'current-demo-poster', 'current-demo-captions',
                           'supplement-wideview', 'supplement-wide', 'supplement-v2'):
            with self.subTest(identifier=identifier):
                self.assertEqual(self.client.get('/api/course/files/lab04/'+identifier).status_code,404)

    def test_lab04_experiment_pages_remain_after_material_cleanup(self):
        lab=next(row for row in catalog()['labs'] if row['id']=='lab04')
        ids=[m['id'] for m in lab['modules']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(ids,['inference','protocol','evaluation'])
        self.assertTrue({'requirements','materials','history','ablations','reliability','deployment'}.isdisjoint(ids))

    def test_sibling_material_resolution_rejects_path_escape(self):
        with tempfile.TemporaryDirectory(prefix='equity_material_guard_') as directory:
            root=Path(directory);source=root/'源码';source.mkdir();(root/'deliverables').mkdir()
            with patch('backend.course.ROOT',source):
                with self.assertRaises(FileNotFoundError):_material_path('../outside.txt')

    def test_real_bounded_lab01_endpoint(self):
        response=self.client.post('/api/labs/lab01/run',json={'task':'rules','source':'P1','target':'C3'})
        self.assertEqual(response.status_code,200,response.text);self.assertTrue(response.json()['proved'])

    def test_real_bounded_lab02_endpoint(self):
        response=self.client.post('/api/labs/lab02/run',json={**self.payload,'task':'uncertain'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertGreater(response.json()['fuzzy']['score'],0)

    def test_experiment_data_has_all_optimization_groups(self):
        # 检查API如何读取CSV，不要求源码包预先带上某次实验的输出。
        files={
            'summary':'end_to_end/summary.csv',
            'indicator_summary':'experiments/summary.csv',
            'sensitivity':'experiments/sensitivity.csv',
            'goal_slicing':'benchmarks/goal_slicing.csv',
            'resolution':'benchmarks/resolution.csv',
            'conflict_summary':'experiments/conflict_summary.csv',
        }
        with tempfile.TemporaryDirectory(prefix='equity_result_api_tests_') as directory:
            root=Path(directory).resolve()
            with patch('backend.api.ROOT',root):
                self.assertFalse(self.client.get('/api/experiments').json()['available'])
                for relative in files.values():
                    path=root/'outputs/lab02'/relative
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text('model,f1\nfixture,0.75\n',encoding='utf-8')
                result=self.client.get('/api/experiments').json()
                self.assertTrue(result['available'])
                for key in files:
                    self.assertEqual(result[key],[{'model':'fixture','f1':0.75}],key)

if __name__=='__main__':unittest.main()
