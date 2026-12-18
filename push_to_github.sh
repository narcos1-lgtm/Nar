#!/bin/bash
# رفع المشروع إلى مستودع GitHub ثم بناء APK عبر GitHub Actions.
# الاستخدام:  ./push_to_github.sh https://github.com/USER/REPO.git
set -e
URL="$1"
if [ -z "$URL" ]; then
  echo "الاستخدام: $0 <رابط المستودع>"
  exit 1
fi
git init -b main 2>/dev/null || { git init; git checkout -b main; }
git add -A
git -c user.name="${GIT_NAME:-streetwatch}" -c user.email="${GIT_EMAIL:-streetwatch@localhost}" \
    commit -m "StreetWatch: initial commit" || true
git remote remove origin 2>/dev/null || true
git remote add origin "$URL"
git push -u origin main
echo
echo "تم الرفع. افتح تبويب Actions في المستودع وتابع بناء Build Android APK."
