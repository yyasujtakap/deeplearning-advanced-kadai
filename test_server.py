#!/usr/bin/env python
import os
import django
from django.core.management import execute_from_command_line

if __name__ == '__main__':
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'catordog.settings')
    try:
        django.setup()
        print("Django設定完了")
        
        # サーバーを起動
        execute_from_command_line(['manage.py', 'runserver', '127.0.0.1:8000', '--noreload'])
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()