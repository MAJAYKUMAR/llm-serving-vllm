{{- define "llm-serving-vllm.name" -}}
{{- .Chart.Name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- define "llm-serving-vllm.labels" -}}
app.kubernetes.io/name: {{ include "llm-serving-vllm.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}
{{- define "llm-serving-vllm.selectorLabels" -}}
app.kubernetes.io/name: {{ include "llm-serving-vllm.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}
