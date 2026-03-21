<template>
  <div class="classifier-container">
    <el-card class="box-card form-card">
      <template #header>
        <div class="card-header">
          <span class="header-title">
            <span class="icon">🔍</span> 
            文本分类输入
          </span>
          <el-tag type="info" effect="plain" round>支持批量</el-tag>
        </div>
      </template>
      
      <el-form :model="form" label-position="top">
        <el-form-item>
          <el-input
            v-model="form.text"
            type="textarea"
            :rows="8"
            placeholder="请输入新闻标题，每行一条...
例如：
1. 央行今日发布最新货币政策
2. 湖人队主场大胜勇士队
3. 新款智能手机销量破百万"
            resize="none"
            class="custom-textarea"
          />
        </el-form-item>
        
        <el-form-item class="action-buttons">
          <el-button type="primary" size="large" @click="classify" :loading="loading" round class="action-btn">
            🚀 开始智能分类
          </el-button>
          <el-button size="large" @click="clear" round class="action-btn">
            🗑️ 清空内容
          </el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <transition name="el-fade-in-linear">
      <div v-if="results.length > 0" class="results-section">
        <div class="results-header">
          <h3>📊 分类结果分析</h3>
          <span class="results-count">共 {{ results.length }} 条记录</span>
        </div>
        
        <el-table :data="results" style="width: 100%" border stripe size="large" :header-cell-style="{background:'#f5f7fa',color:'#606266'}">
          <el-table-column type="index" width="60" align="center" label="序号" />
          <el-table-column prop="text" label="新闻标题" min-width="250">
             <template #default="scope">
               <div class="text-cell">{{ scope.row.text }}</div>
             </template>
          </el-table-column>
          
          <el-table-column prop="label" label="预测类别" width="150" align="center">
            <template #default="scope">
              <el-tag :type="getTagType(scope.row.label)" effect="dark" size="large" class="category-tag">
                {{ scope.row.label }}
              </el-tag>
            </template>
          </el-table-column>
          
          <el-table-column prop="confidence" label="AI 置信度" width="200" align="center">
             <template #default="scope">
               <div class="confidence-wrapper">
                 <el-progress 
                   :percentage="Math.round(scope.row.confidence * 100)" 
                   :status="getConfidenceStatus(scope.row.confidence)"
                   :stroke-width="15"
                   text-inside
                 />
               </div>
             </template>
          </el-table-column>
        </el-table>
      </div>
    </transition>
    
    <el-alert
      v-if="error"
      :title="error"
      type="error"
      show-icon
      effect="dark"
      style="margin-top: 20px;"
    />
  </div>
</template>

<script setup>
import { ref, reactive } from 'vue'
import axios from 'axios'

const form = reactive({
  text: ''
})

const loading = ref(false)
const results = ref([])
const error = ref('')

const classify = async () => {
  if (!form.text.trim()) {
    return
  }

  loading.value = true
  error.value = ''
  results.value = []

  const lines = form.text.split('\n').filter(line => line.trim() !== '')

  try {
    const response = await axios.post('/api/predict', {
      text: lines
    })

    const apiResult = response.data
    
    // 模拟一点延迟让用户感觉到"正在计算" (可选)
    // await new Promise(r => setTimeout(r, 500));

    results.value = apiResult.map(item => ({
      text: item.text,
      label: item.class_name,
      confidence: item.prob
    }))

  } catch (err) {
    console.error(err)
    error.value = err.response?.data?.error || '分类过程中发生错误，请检查后端服务是否启动。'
  } finally {
    loading.value = false
  }
}

const clear = () => {
  form.text = ''
  results.value = []
  error.value = ''
}

const getTagType = (label) => {
  if (!label) return 'info'
  const map = {
    'finance': 'success',
    '财经': 'success',
    'tech': 'primary',
    '科技': 'primary',
    'sport': 'warning',
    '体育': 'warning',
    'game': 'danger',
    '游戏': 'danger',
    'entertainment': 'danger',
    '娱乐': 'danger',
    'auto': 'info',
    '汽车': 'info',
    'house': 'success',
    '房产': 'success',
    'edu': 'warning',
    '教育': 'warning'
  }
  const lowerLabel = label.toLowerCase()
  for (const key in map) {
    if (lowerLabel.includes(key)) return map[key]
  }
  return '' 
}

const getConfidenceStatus = (prob) => {
  if (prob >= 0.9) return 'success'
  if (prob >= 0.7) return '' // default blue
  if (prob >= 0.5) return 'warning'
  return 'exception'
}
</script>

<style scoped>
.classifier-container {
  width: 100%;
}

.form-card {
  margin-bottom: 30px;
  border-radius: 12px;
  box-shadow: 0 4px 16px rgba(0,0,0,0.05) !important;
  border: none;
  overflow: hidden;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.header-title {
  font-size: 1.1rem;
  font-weight: 600;
  display: flex;
  align-items: center;
  gap: 8px;
}

.custom-textarea :deep(.el-textarea__inner) {
  padding: 15px;
  font-size: 1rem;
  line-height: 1.6;
  border-radius: 8px;
  background-color: #f9fafc;
  transition: all 0.3s;
}

.custom-textarea :deep(.el-textarea__inner):focus {
  background-color: #fff;
  box-shadow: 0 0 0 2px rgba(64, 158, 255, 0.2);
}

.action-buttons {
  margin-bottom: 0 !important;
  text-align: right;
  display: flex;
  justify-content: flex-end;
  gap: 15px;
}

.action-btn {
  padding-left: 25px;
  padding-right: 25px;
  font-weight: 500;
  letter-spacing: 0.5px;
}

.results-section {
  background: white;
  padding: 25px;
  border-radius: 12px;
  box-shadow: 0 4px 16px rgba(0,0,0,0.05);
  animation: slideUp 0.5s ease-out;
}

@keyframes slideUp {
  from { opacity: 0; transform: translateY(20px); }
  to { opacity: 1; transform: translateY(0); }
}

.results-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 20px;
  border-bottom: 1px solid #ebeef5;
  padding-bottom: 15px;
}

.results-header h3 {
  margin: 0;
  font-size: 1.2rem;
  color: #303133;
}

.results-count {
  color: #909399;
  font-size: 0.9rem;
}

.text-cell {
  font-weight: 500;
  color: #303133;
}

.category-tag {
  min-width: 60px;
  text-align: center;
}

.confidence-wrapper {
  width: 90%;
  margin: 0 auto;
}
</style>
