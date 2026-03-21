<script setup>
import NewsClassifier from './components/NewsClassifier.vue'
</script>

<template>
  <el-container class="layout-container">
    <el-header class="app-header">
      <div class="header-content">
        <div class="logo">
          <span class="logo-icon">📰</span>
          <h1>BERT 新闻智能分类系统</h1>
        </div>
        <div class="header-subtitle">基于深度学习的高精度文本分类</div>
      </div>
    </el-header>
    
    <el-main class="app-main">
      <NewsClassifier />
    </el-main>

    <el-footer class="app-footer">
      <p>© 2024 NLP Model Project | Powered by BERT & Vue 3</p>
    </el-footer>
  </el-container>
</template>

<style>
body {
  margin: 0;
  font-family: 'Helvetica Neue', Helvetica, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', '微软雅黑', Arial, sans-serif;
  background-color: #f0f2f5;
  color: #303133;
}

.layout-container {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.app-header {
  background: linear-gradient(135deg, #1f4037 0%, #99f2c8 100%); /* 清新绿意渐变 */
  background: linear-gradient(135deg, #3a7bd5 0%, #3a6073 100%); /* 这里的蓝色系更商务科技一点，我选蓝色系 */
  color: white;
  height: auto !important;
  padding: 2rem 0;
  box-shadow: 0 2px 12px 0 rgba(0,0,0,0.1);
}

.header-content {
  max-width: 1200px;
  margin: 0 auto;
  text-align: center;
}

.logo {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 15px;
  margin-bottom: 10px;
}

.logo-icon {
  font-size: 2.5rem;
}

.app-header h1 {
  margin: 0;
  font-size: 2rem;
  font-weight: 600;
  letter-spacing: 1px;
}

.header-subtitle {
  opacity: 0.9;
  font-size: 1rem;
  font-weight: 300;
}

.app-main {
  flex: 1;
  width: 100%;
  max-width: 1000px; /* 稍微宽一点 */
  margin: 0 auto;
  padding: 40px 20px;
}

.app-footer {
  text-align: center;
  color: #909399;
  font-size: 0.9rem;
  padding: 20px;
  background-color: #fff;
  border-top: 1px solid #ebeef5;
}
</style>
